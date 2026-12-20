"""Experiment runner: one task (instance, method, TP, TR) per fresh process pinned to one logical CPU.

Each task is solved once up to --max_time (0 = no limit, stopped only by the memory cap --mem_gb) and the
expansions and lower bound at the --checkpoints times are recorded. Tasks are placed on CPU slots (--layout
logical or physical, one task per core with the hyper-thread sibling left idle), started only if memory
admission and the free-memory guard allow, and appended to results.jsonl. A rerun skips finished (task, rep)
units. Tasks that differ only in an irrelevant TP (same set of immovable blocks) are solved once and copied.

Algorithms: astar, wa_<w>, gbfs, mbpr, astar_h0, astar_zero, astar_lb, astar_eager; suffix _lg = legacy h_d.
Instance list: --pids_file (JSON dict, JSON list or CSV grid,yor,pid), intersected with --grids, --yors, --n.

  python -m psrp.runner --set dev --algos astar,wa_1.05 --out_dir results/<run>
  python -m psrp.runner --set dev --algos astar,wa_1.05 --layout physical --sockets 0,1 --per_socket 4 \\
      --mem_gb 12 --max_time 300 --checkpoints 1,10,30,60,120,300 --out_dir results/<run>
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from psrp.sysmon import _parse_cores, _rss_bytes, _mem_available_gb, monitor, _sh  # noqa: E402

GRIDS = ["10X10", "15X10", "20X10"]
YORS = ["0.3", "0.5", "0.7"]
SYS_ROOT = "/sys/devices/system"
MEM_FACTOR = 1.05             # per-task headroom in the admission rule
INVALID_STATUSES = ("mem_pressure", "hard_timeout", "memory_error")   # + crashed_*
H_MODE_ALGOS = {"astar_h0": "h0", "astar_zero": "zero"}               # SearchSolver heuristic_mode
PLACEMENT_KEYS = ("core", "phys_core", "socket", "numa_node", "siblings", "sibling_idle_by_construction",
                  "n_running", "mem_node")


LOCKED_SETS = ("test",)


def set_dir(set_name):
    if set_name == "gen":
        return Path(os.environ.get("PSRP_GEN_ROOT", ROOT / "examples" / "general_yards"))
    return ROOT / "instances" / set_name


def manifest_path(set_name):
    return ROOT / "instances" / "manifest.json"


def problem_path(set_name, grid, yor, pid):
    return set_dir(set_name) / grid / f"YOR{yor}" / f"problem_{pid}" / f"problem_{pid}.txt"


def tp_value(tp):
    return float("inf") if tp in ("inf", "∞") else float(tp)


def fixed_set(blocks, tp):
    t = tp_value(tp)
    return tuple(i for i, b in enumerate(blocks) if not b.is_target and b.weight > t)


class _Hard(Exception):
    pass


def encode_path(blocks0, path):
    """Solution path -> [(initial block index, new x, new y)]; a temporary retrieval is (index, -1, -1)."""
    sig = lambda b: (b.x, b.y, b.w, b.h, round(b.weight, 2)) + (() if b.shape is None else (b.shape,))
    cur = {sig(b): i for i, b in enumerate(blocks0)}
    moves = []
    for a, b in zip(path, path[1:]):
        sb = {sig(x) for x in b.blocks}
        gone = [s for s in cur if s not in sb]
        new = [s for s in sb if s not in cur]
        bi = cur.pop(gone[0])
        if new:
            cur[new[0]] = bi
            moves.append([bi, new[0][0], new[0][1]])
        else:
            moves.append([bi, -1, -1])
    return moves


LEGACY_SUFFIX = "_lg"    # algorithm name suffix: legacy Dijkstra h_d


def algo_impl(algo):
    """Algorithm name -> SearchSolver hd_impl; None for mbpr, astar_h0, astar_zero (no h_d)."""
    if algo == "mbpr" or algo in H_MODE_ALGOS:
        return None
    return "legacy" if algo.endswith(LEGACY_SUFFIX) else "dom"


def algo_base(algo):
    """Name without the _lg suffix (astar_lg -> astar)."""
    return algo[:-len(LEGACY_SUFFIX)] if algo_impl(algo) == "legacy" else algo


def algo_h_mode(algo):
    """Algorithm name -> SearchSolver heuristic_mode ("hd" | "h0" | "zero"); None for mbpr."""
    if algo == "mbpr":
        return None
    return H_MODE_ALGOS.get(algo_base(algo), "hd")


def validate_algos(algos):
    """Reject _lg variants of algorithms without h_d. Returns an error message or None."""
    for a in algos:
        b = algo_base(a)
        if b != a and (b == "mbpr" or b in H_MODE_ALGOS):
            return f"{a}: {b} does not use h_d, so it has no {LEGACY_SUFFIX} variant."
    return None


def make_solver(algo, gw, gh, M, yard=None):
    """yard: psrp Yard object (gen set) or None (rectangular yard, exit on the right edge)."""
    if algo == "mbpr":
        from psrp.mbpr import MBPRSolver
        return MBPRSolver(gw, gh, M=M, yard=yard), "mbpr", False
    from psrp.solver import SearchSolver
    base = algo_base(algo)
    proxy = "lb" if base == "astar_lb" else "tight"
    s = SearchSolver(gw, gh, M=M, lazy_proxy=proxy, hd_impl=algo_impl(algo) or "dom",
                       heuristic_mode=algo_h_mode(algo), yard=yard)
    name = "astar" if base.startswith("astar") else base
    lazy = base != "astar_eager"
    return s, name, lazy


def _row_impl(r):
    """hd_impl of a result row; rows without the field count as legacy (None for mbpr)."""
    if "hd_impl" in r:
        return r["hd_impl"]
    return None if r.get("algo") == "mbpr" else "legacy"


def _is_current(r, task):
    """Is row r a valid result for task: same instance file, h_d implementation and access rule.
    A missing access field means "exit"."""
    return (r.get("file_sha") == task["file_sha"] and _row_impl(r) == algo_impl(task["algo"])
            and r.get("access", "exit") == task.get("access", "exit"))


# -- resume unit (task, rep) --
def row_key(r):
    """Resume key of a row or task; a missing rep means 0."""
    return (r["grid"], r["yor"], r["pid"], r["algo"], r["tp"], r.get("rep", 0))


def is_invalid(r):
    """Invalid row (memory pressure, crash, hard timeout): to be rerun under the same condition."""
    st = str(r.get("status"))
    return st in INVALID_STATUSES or st.startswith("crashed_")


def load_done(res_path):
    """results.jsonl -> {row_key: last row}."""
    done = {}
    if Path(res_path).exists():
        for line in open(res_path):
            if line.strip():
                r = json.loads(line)
                done[row_key(r)] = r
    return done


def lpt_key(t):
    """Order larger grids, higher YOR and slower algorithms first (LPT heuristic)."""
    order = {"astar_eager": 0, "astar_lb": 1, "astar": 2}
    return (-GRIDS.index(t["grid"]) if t["grid"] in GRIDS else 0, -float(t["yor"]),
            0 if algo_impl(t["algo"]) == "legacy" else 1, order.get(algo_base(t["algo"]), 3))


def pending_units(tasks, done, repeat=1, rerun_invalid=False):
    """Unfinished (task, rep) units as task dicts with rep, ordered by rep then LPT.
    Finished = the last row of the same key is current; with rerun_invalid, invalid rows are unfinished."""
    out = []
    for rep in range(repeat):
        for t in tasks:
            u = dict(t, rep=rep)
            r = done.get(row_key(u))
            if r is None or not _is_current(r, t) or (rerun_invalid and is_invalid(r)):
                out.append(u)
    out.sort(key=lambda u: (u["rep"],) + lpt_key(u))
    return out


# -- instance list (--pids_file) --
def _norm_grid(g):
    return str(g).strip().upper()


def _norm_yor(y):
    s = str(y).strip()
    if s.upper().startswith("YOR"):
        s = s[3:]
    return f"{float(s):g}"


def load_pids_file(path):
    """--pids_file (JSON dict, JSON list or CSV) -> {(grid, yor): set(pid)}."""
    p = Path(path)
    out = {}

    def add(g, y, pid):
        out.setdefault((_norm_grid(g), _norm_yor(y)), set()).add(int(pid))

    text = p.read_text()
    if p.suffix.lower() == ".csv":
        rows = [r for r in csv.reader(text.splitlines()) if r and any(x.strip() for x in r)]
        if not rows:
            return out
        hdr = [x.strip().lower() for x in rows[0]]
        if {"grid", "yor", "pid"} <= set(hdr):
            gi, yi, pi = hdr.index("grid"), hdr.index("yor"), hdr.index("pid")
            rows = rows[1:]
        else:
            gi, yi, pi = 0, 1, 2
        for r in rows:
            add(r[gi], r[yi], r[pi])
        return out
    obj = json.loads(text)
    if isinstance(obj, dict):
        for g, d in obj.items():
            for y, pids in d.items():
                for pid in pids:
                    add(g, y, pid)
    elif isinstance(obj, list):
        for t in obj:
            add(t["grid"], t["yor"], t["pid"])
    else:
        raise ValueError(f"{path}: JSON must be a dict or a list")
    return out


def select_pids(grid, yor, n, pids_map=None):
    """Instance ids of a domain: 1..n, intersected with the list in pids_map if given."""
    if pids_map is None:
        return list(range(1, n + 1))
    want = pids_map.get((_norm_grid(grid), _norm_yor(yor)), set())
    return sorted(p for p in want if 1 <= p <= n)


def build_tasks(set_name, grids, yors, n, algos, tps, tr, pids_map=None, access="exit"):
    """Return (tasks, aliases); aliases are (key (grid, yor, pid, algo, tp) of the solved task, copied task).
    access is recorded in tasks only when it is not "exit"."""
    from psrp.problem_loader import load_instance
    tasks, aliases, keymap = [], [], {}
    for grid in grids:
        for yor in yors:
            for pid in select_pids(grid, yor, n, pids_map):
                p = problem_path(set_name, grid, yor, pid)
                raw = open(p, "rb").read()
                sha = hashlib.sha256(raw).hexdigest()[:16]
                _, _, blocks, _ = load_instance(str(p))
                for algo in algos:
                    for tp in tps:
                        t = {"set": set_name, "grid": grid, "yor": yor, "pid": pid, "algo": algo, "tp": tp, "tr": tr,
                             "file_sha": sha}
                        if access != "exit":
                            t["access"] = access
                        k = (sha, fixed_set(blocks, tp), tr, algo)
                        if k in keymap:
                            aliases.append((keymap[k], t))
                        else:
                            keymap[k] = (grid, yor, pid, algo, tp)
                            tasks.append(t)
    return tasks, aliases


# -- CPU placement --
def _read(path):
    with open(path) as f:
        return f.read().strip()


def _cpulist(s):
    return _parse_cores(s) if s.strip() else []


def read_topology(sys_root=SYS_ROOT):
    """Online logical CPU -> {"siblings", "phys_core", "socket", "numa_node"}; phys_core = lowest sibling id.
    Empty if sysfs is unreadable (each CPU is then its own sibling, on socket 0 and node 0)."""
    root = Path(sys_root)
    node_of = {}
    for nd in sorted(root.glob("node/node[0-9]*")):
        try:
            for c in _cpulist(_read(nd / "cpulist")):
                node_of[c] = int(nd.name[4:])
        except (OSError, ValueError):
            pass
    try:
        online = set(_cpulist(_read(root / "cpu" / "online")))
    except (OSError, ValueError):
        online = None
    topo = {}
    for cd in root.glob("cpu/cpu[0-9]*"):
        c = int(cd.name[3:])
        if online is not None and c not in online:
            continue
        t = cd / "topology"
        try:
            sib = sorted(_cpulist(_read(t / "thread_siblings_list")))
            pkg = int(_read(t / "physical_package_id"))
        except (OSError, ValueError):
            continue
        topo[c] = {"siblings": sib or [c], "phys_core": min(sib or [c]), "socket": pkg,
                   "numa_node": node_of.get(c, pkg)}
    return topo


def _cpu_info(topo, c):
    return topo.get(c) or {"siblings": [c], "phys_core": c, "socket": 0, "numa_node": 0}


def select_slots(topo, candidates, layout="logical", sockets=None, per_socket=None, max_concurrent=None):
    """Candidate logical CPUs -> slots [{core, phys_core, socket, numa_node, siblings, sibling_idle_by_construction}].

    logical : candidate order; per_socket and max_concurrent keep the leading entries.
    physical: the lowest candidate CPU of each physical core, so two siblings never both become slots;
              slots alternate between sockets, each in physical-core order.
    sockets restricts the CPUs. sibling_idle_by_construction: no slot is a sibling of another slot."""
    info = lambda c: _cpu_info(topo, c)
    cands = list(dict.fromkeys(int(c) for c in candidates))
    if sockets is not None:
        sockets = set(sockets)
        cands = [c for c in cands if info(c)["socket"] in sockets]
    if layout == "physical":
        by_phys = {}
        for c in sorted(cands):
            by_phys.setdefault((info(c)["socket"], info(c)["phys_core"]), c)
        per = {}
        for (sk, _), c in sorted(by_phys.items()):
            per.setdefault(sk, []).append(c)
        if per_socket is not None:
            per = {sk: lst[:per_socket] for sk, lst in per.items()}
        lists = [per[sk] for sk in sorted(per)]
        order = [lst[i] for i in range(max((len(x) for x in lists), default=0)) for lst in lists if i < len(lst)]
    elif layout == "logical":
        order = cands
        if per_socket is not None:
            cnt, kept = {}, []
            for c in order:
                sk = info(c)["socket"]
                if cnt.get(sk, 0) < per_socket:
                    cnt[sk] = cnt.get(sk, 0) + 1
                    kept.append(c)
            order = kept
    else:
        raise ValueError(f"layout must be logical or physical: {layout!r}")
    if max_concurrent is not None:
        order = order[:max_concurrent]
    used = set(order)
    slots = []
    for c in order:
        i = info(c)
        sib = [s for s in i["siblings"] if s != c]
        slots.append({"core": c, "phys_core": i["phys_core"], "socket": i["socket"], "numa_node": i["numa_node"],
                      "siblings": sib, "sibling_idle_by_construction": not (set(sib) & used)})
    return slots


def node_avail_gb(sys_root=SYS_ROOT):
    """Available memory per NUMA node in GiB: MemFree + Active(file) + Inactive(file) + SReclaimable."""
    out = {}
    for nd in sorted(Path(sys_root).glob("node/node[0-9]*")):
        try:
            kv = {}
            for line in open(nd / "meminfo"):
                p = line.split()            # "Node 0 MemFree:   62319388 kB"
                if len(p) >= 4:
                    kv[p[2].rstrip(":")] = int(p[3])
        except (OSError, ValueError):
            continue
        kb = sum(kv.get(k, 0) for k in ("MemFree", "Active(file)", "Inactive(file)", "SReclaimable"))
        out[int(nd.name[4:])] = kb / 2 ** 20
    return out


def mem_node_of(slot):
    """Memory node of a slot: mem_node from --mem_nodes, else its own node (local allocation)."""
    mn = slot.get("mem_node")
    return slot["numa_node"] if mn is None else mn


def assign_mem_nodes(slots, spec):
    """Parse --mem_nodes (comma list of memory nodes in slot order; None or empty = own node of each slot).
    Raises ValueError if an entry is not an integer or the count differs from the slot count."""
    if spec is None or str(spec).strip() == "":
        return [dict(s, mem_node=s["numa_node"]) for s in slots]
    try:
        nodes = [int(x) for x in str(spec).split(",")]
    except ValueError as e:
        raise ValueError(f"--mem_nodes must be a comma list of integers: {spec!r}") from e
    if len(nodes) != len(slots):
        raise ValueError(f"--mem_nodes has {len(nodes)} entries but there are {len(slots)} slots (slots {[s['core'] for s in slots]})")
    return [dict(s, mem_node=n) for s, n in zip(slots, nodes)]


def admit(slots, mem_gb, memavail_gb, node_avail, reserve_gb=10.0, node_reserve_gb=5.0, factor=MEM_FACTOR):
    """Memory admission rule. Returns (admitted slots, record). Requires
      global: K * factor * mem_gb <= memavail_gb - reserve_gb
      node:   n_node * factor * mem_gb <= node_avail[node] - node_reserve_gb (nodes missing from node_avail are skipped)
    Nodes are counted by memory node (mem_node, default numa_node). While violated, drop one slot: the last slot
    of the node with the largest deficit, else the last slot of the list. May end with zero slots."""
    per_task = factor * mem_gb
    kept, removed = list(slots), []
    eps = 1e-9
    while kept:
        counts = {}
        for s in kept:
            counts[mem_node_of(s)] = counts.get(mem_node_of(s), 0) + 1
        worst, worst_def = None, eps
        for nd in sorted(counts):
            if nd not in node_avail:
                continue
            deficit = counts[nd] * per_task - (node_avail[nd] - node_reserve_gb)
            if deficit > worst_def:
                worst, worst_def = nd, deficit
        if worst is not None:
            i = max(j for j, s in enumerate(kept) if mem_node_of(s) == worst)
            removed.append({"core": kept[i]["core"], "numa_node": worst, "reason": f"node{worst}"})
            kept.pop(i)
            continue
        if len(kept) * per_task > memavail_gb - reserve_gb + eps:
            s = kept.pop()
            removed.append({"core": s["core"], "numa_node": mem_node_of(s), "reason": "global"})
            continue
        break
    per_node = {}
    for s in kept:
        per_node[mem_node_of(s)] = per_node.get(mem_node_of(s), 0) + 1
    info = {"enabled": True, "factor": factor, "mem_gb": mem_gb, "per_task_gb": round(per_task, 3),
            "memavail_gb": round(memavail_gb, 2), "reserve_gb": reserve_gb,
            "node_avail_gb": {str(k): round(v, 2) for k, v in sorted(node_avail.items())},
            "node_reserve_gb": node_reserve_gb, "k_requested": len(slots), "k_admitted": len(kept),
            "per_node": {str(k): v for k, v in sorted(per_node.items())},
            "global_need_gb": round(len(kept) * per_task, 2), "removed": removed, "reduced": bool(removed)}
    return kept, info


def _cpu_times(cpus):
    """Per-CPU (busy, total) jiffies from /proc/stat; busy = total - idle - iowait."""
    out, want = {}, {f"cpu{c}" for c in cpus}
    if not want:
        return out
    try:
        with open("/proc/stat") as f:
            for line in f:
                if not line.startswith("cpu"):
                    break
                p = line.split()
                if p[0] in want:
                    v = [int(x) for x in p[1:9]]
                    tot = sum(v)
                    out[int(p[0][3:])] = (tot - v[3] - (v[4] if len(v) > 4 else 0), tot)
    except (OSError, ValueError):
        pass
    return out


def _busy_frac(a, b):
    tb = sum(b[c][0] - a[c][0] for c in a if c in b)
    tt = sum(b[c][1] - a[c][1] for c in a if c in b)
    return round(tb / tt, 3) if tt > 0 else None


_NR_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}
_NR_GET_MEMPOLICY = {"x86_64": 239, "aarch64": 236}
MPOL_DEFAULT, MPOL_PREFERRED = 0, 1


def _set_local_mempolicy():
    """Reset this process memory policy to the default (local allocation). True on success."""
    nr = _NR_SET_MEMPOLICY.get(platform.machine())
    if nr is None:
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.syscall(ctypes.c_long(nr), ctypes.c_int(MPOL_DEFAULT), None, ctypes.c_ulong(0)) == 0
    except Exception:  # noqa: BLE001
        return False


def _set_preferred_mempolicy(node):
    """Set MPOL_PREFERRED(node): allocate on that node first and spill to others when full. True on success.
    maxnode is the bit count + 1 (kernel convention)."""
    nr = _NR_SET_MEMPOLICY.get(platform.machine())
    if nr is None or int(node) < 0 or int(node) >= 64:
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mask = ctypes.c_ulong(1 << int(node))
        return libc.syscall(ctypes.c_long(nr), ctypes.c_int(MPOL_PREFERRED), ctypes.byref(mask),
                            ctypes.c_ulong(64 + 1)) == 0
    except Exception:  # noqa: BLE001
        return False


def _get_mempolicy():
    """This process memory policy as (mode, node list), for tests; None on failure."""
    nr = _NR_GET_MEMPOLICY.get(platform.machine())
    if nr is None:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mode, mask = ctypes.c_int(-1), ctypes.c_ulong(0)
        if libc.syscall(ctypes.c_long(nr), ctypes.byref(mode), ctypes.byref(mask), ctypes.c_ulong(64 + 1),
                        None, ctypes.c_ulong(0)) != 0:
            return None
        return mode.value, sorted(b for b in range(64) if mask.value >> b & 1)
    except Exception:  # noqa: BLE001
        return None


def apply_slot_mempolicy(slot, local_mempolicy):
    """Memory policy of a worker: untouched for logical layout, (None, None); for physical, MPOL_PREFERRED(mem_node)
    if mem_node differs from the own node, else local. Returns (mempolicy_local, mempolicy string)."""
    if not local_mempolicy:
        return None, None
    mn = slot.get("mem_node")
    if mn is not None and mn != slot.get("numa_node"):
        if _set_preferred_mempolicy(mn):
            return False, f"preferred:{int(mn)}"
        ok = _set_local_mempolicy()
        return ok, ("local(fallback)" if ok else None)
    ok = _set_local_mempolicy()
    return ok, ("local" if ok else None)


def _placement(slot):
    return {k: slot.get(k) for k in PLACEMENT_KEYS}


# -- worker --
def run_task(task, slot, cfg, q):
    core = slot["core"]
    os.sched_setaffinity(0, {core})
    mpol, mpol_name = apply_slot_mempolicy(slot, cfg.get("local_mempolicy"))
    sib = slot.get("siblings") or []
    sib0 = _cpu_times(sib)
    from psrp.problem_loader import load_instance
    gw, gh, blocks, yard = load_instance(str(problem_path(task["set"], task["grid"], task["yor"], task["pid"])))
    solver, algo_name, lazy = make_solver(task["algo"], gw, gh, cfg["M"], yard)
    cap = cfg["mem_gb"] * 1024 ** 3
    done = threading.Event()
    peak = [0]
    t0 = time.perf_counter()

    def watch():
        while not done.wait(0.5):
            r = _rss_bytes()
            peak[0] = max(peak[0], r)
            if r > cap and solver.stop_request is None:
                solver.stop_request = "mem_limit"

    threading.Thread(target=watch, daemon=True).start()

    def _alarm(signum, frame):
        raise _Hard()
    signal.signal(signal.SIGALRM, _alarm)
    signal.signal(signal.SIGUSR1, lambda *_: setattr(solver, "stop_request", "mem_pressure"))
    # max_time 0 = no time limit (reference run): stops only at the memory cap or an external signal
    tl = cfg["max_time"] or None
    if tl:
        signal.alarm(int(tl * 1.2 + 120))
    load0 = os.getloadavg()
    path, status = None, None
    try:
        if algo_name == "mbpr":
            path = solver.solve(blocks, transporter=tp_value(task["tp"]), temp_retrieve=task["tr"],
                                ti_enabled=True, time_limit=tl)
        else:
            path = solver.solve(blocks, algo=algo_name, transporter=tp_value(task["tp"]), temp_retrieve=task["tr"],
                                ti_enabled=True, node_limit=10 ** 12, time_limit=tl,
                                lazy=lazy, checkpoints=cfg["checkpoints"], access=task.get("access", "exit"))
        status = solver.stats.get("status")
    except _Hard:
        status = "hard_timeout"
    except MemoryError:
        status = "memory_error"
    finally:
        signal.alarm(0)
        elapsed = time.perf_counter() - t0
        done.set()
    peak[0] = max(peak[0], _rss_bytes())
    load1 = os.getloadavg()
    s = solver.stats
    f = path[-1] if path else None
    rec = dict(task)
    rec.update(_placement(slot))
    rec.update({
        "rep": task.get("rep", 0), "status": status, "M": cfg["M"], "hd_impl": algo_impl(task["algo"]),
        "h_mode": algo_h_mode(task["algo"]),
        "solve_s": round(elapsed, 3) if status == "solved" else None, "elapsed_s": round(elapsed, 3),
        "moves": f.move_count if f else None, "dist": f.total_distance if f else None,
        "J": (f.move_count * cfg["M"] + f.total_distance) if f else None,
        "dist_lt_M": s.get("dist_lt_M"),
        "n_tr": sum(1 for st in path if st.move_type == "TR") if path else None,
        "nodes": s.get("nodes"), "hd_calls": s.get("hd_calls"), "generated": s.get("generated"),
        "requeued": s.get("requeued"), "hd_time": round(s.get("hd_time") or 0.0, 3),
        "lb_raw": s.get("lb_raw"), "checkpoints": s.get("checkpoints"),
        "path": encode_path(blocks, path) if (path and cfg.get("save_path")) else None,
        "peak_rss_mb": round(peak[0] / 2 ** 20),
        "load_start": round(load0[0], 2), "load_end": round(load1[0], 2),
        "loadavg_start": [round(x, 2) for x in load0], "loadavg_end": [round(x, 2) for x in load1],
        "sibling_busy": _busy_frac(sib0, _cpu_times(sib)) if sib else None,
        "mempolicy_local": mpol, "mempolicy": mpol_name,
    })
    if algo_name == "mbpr":
        rec.update({k: s.get(k) for k in ("n_obs", "n_reloc", "cleared", "stuck_ti_reachable")})
    if not tl or cfg.get("ref_run"):             # mark reference-run rows
        rec.update({"max_time": cfg["max_time"] if tl else 0, "mem_gb": cfg["mem_gb"]})
    q.put(rec)


def _pin_parent(slots, topo):
    """Physical layout: move the runner (parent) to the highest allowed CPU that is neither a slot nor a slot sibling."""
    busy = set()
    for s in slots:
        busy.add(s["core"])
        busy.update(s["siblings"])
    spare = sorted(set(os.sched_getaffinity(0)) - busy)
    if not spare:
        return None
    os.sched_setaffinity(0, {spare[-1]})
    return spare[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="dev", choices=["dev", "test", "gen"])
    ap.add_argument("--grids", default=",".join(GRIDS))
    ap.add_argument("--yors", default=",".join(YORS))
    ap.add_argument("--n", type=int, default=None, help="first n instances per domain (default: all)")
    ap.add_argument("--pids_file", default=None,
                    help="only these instances (JSON {grid: {yor: [pid]}}, JSON [{grid,yor,pid}], or CSV grid,yor,pid)")
    ap.add_argument("--algos", default="astar")
    ap.add_argument("--tps", default="inf", help="comma list, e.g. inf,600,400")
    ap.add_argument("--tr", default="on", choices=["on", "off"])
    ap.add_argument("--access", default="last", choices=["exit", "last"],
                    help="access rule: last (default) = BFS from the exit only at the start and after a TR, otherwise from the "
                         "cell of the block placed last; exit = BFS from the exit before every move. "
                         "mbpr plans under the exit rule, which is also legal under last")
    ap.add_argument("--M", type=float, default=10000.0)
    ap.add_argument("--max_time", type=float, default=300.0,
                    help="time limit per task in seconds; 0 = none (reference run, stops only at the --mem_gb memory cap)")
    ap.add_argument("--ref_run", action="store_true",
                    help="mark reference-run rows: record max_time and mem_gb in each row even with a time limit "
                         "(always recorded for --max_time 0)")
    ap.add_argument("--checkpoints", default="1,10,60,300")
    ap.add_argument("--checkpoint_every", type=float, default=0.0,
                    help="add a progress record (expansions, generated, h evaluations, minimum OPEN key) every this many seconds (0 = none)")
    ap.add_argument("--repeat", type=int, default=1, help="run each task R times (rep = 0..R-1, to measure timing variation)")
    ap.add_argument("--rerun_invalid", action="store_true",
                    help="on resume, rerun invalid rows (mem_pressure, crashed_*, hard_timeout, memory_error)")
    ap.add_argument("--layout", default="logical", choices=["logical", "physical"],
                    help="logical = one task per logical CPU in --cores; physical = one per physical core, hyper-thread sibling left idle")
    ap.add_argument("--cores", default=None,
                    help="candidate logical CPUs (default: 0-11 for logical, this process CPU affinity for physical)")
    ap.add_argument("--sockets", default=None, help="sockets to use (e.g. 0 or 0,1)")
    ap.add_argument("--per_socket", type=int, default=None, help="slots per socket (e.g. 4)")
    ap.add_argument("--max_concurrent", type=int, default=None, help="upper bound on the number of concurrent tasks K")
    ap.add_argument("--mem_nodes", default=None,
                    help="comma list of NUMA nodes for each slot's memory, in slot order (e.g. 0,0,1,1; default: own node). "
                         "A different node sets MPOL_PREFERRED and is used by the admission rule (physical layout only)")
    ap.add_argument("--admission", default="auto", choices=["auto", "on", "off"],
                    help="memory admission rule at start (auto = physical layout only)")
    ap.add_argument("--reserve_gb", type=float, default=10.0, help="global reserve for the admission rule (GiB)")
    ap.add_argument("--node_reserve_gb", type=float, default=5.0, help="per-node reserve for the admission rule (GiB)")
    ap.add_argument("--mem_gb", type=float, default=8.0,
                    help="memory cap: RSS limit per task in GiB; exceeding it stops the task with status mem_limit")
    ap.add_argument("--min_free_gb", type=float, default=20.0)
    ap.add_argument("--emergency_gb", type=float, default=10.0)
    ap.add_argument("--allow_test", action="store_true", help="allow evaluation on the locked test set")
    ap.add_argument("--save_path", action="store_true", help="store the solution path (move list) in the results")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    if args.set in LOCKED_SETS:
        lock = json.load(open(set_dir(args.set) / "LOCKED.json"))
        if not args.allow_test:
            sys.exit(f"The {args.set} set is locked (LOCKED.json). Evaluate it only with --allow_test.")
        if lock.get("evaluation_performed"):
            print(f"warning: the {args.set} set has already been evaluated.", flush=True)

    algos = args.algos.split(",")
    err = validate_algos(algos)
    if err:
        sys.exit(err)
    if args.repeat < 1:
        sys.exit("--repeat must be at least 1")

    # slots: placement, concurrency, memory admission
    topo = read_topology()
    affinity0 = sorted(os.sched_getaffinity(0))
    if args.layout == "physical":
        cand = _parse_cores(args.cores) if args.cores else affinity0
    else:
        cand = _parse_cores(args.cores or "0-11")
    sockets = [int(x) for x in args.sockets.split(",")] if args.sockets else None
    slots = select_slots(topo, cand, args.layout, sockets, args.per_socket, args.max_concurrent)
    try:
        slots = assign_mem_nodes(slots, args.mem_nodes)
    except ValueError as e:
        sys.exit(str(e))
    if args.mem_nodes and args.layout != "physical":
        sys.exit("--mem_nodes requires --layout physical (logical does not change the worker memory policy)")
    if sockets is not None:
        missing = sorted(set(sockets) - {s["socket"] for s in slots})
        if missing:
            print(f"warning: no candidate CPU on socket {missing} (candidates {cand[:4]}..., check CPU affinity and --cores)", flush=True)
    if args.admission == "on" or (args.admission == "auto" and args.layout == "physical"):
        slots, admission = admit(slots, args.mem_gb, _mem_available_gb(), node_avail_gb(),
                                 args.reserve_gb, args.node_reserve_gb)
        if admission["reduced"]:
            print(f"warning: memory admission reduced K {admission['k_requested']} -> {admission['k_admitted']} "
                  f"(MemAvailable {admission['memavail_gb']} GiB, nodes {admission['node_avail_gb']}, "
                  f"per task {admission['per_task_gb']} GiB)", flush=True)
    else:
        admission = {"enabled": False}
    if not slots:
        sys.exit("No slots (check candidate CPUs, sockets and memory admission).")
    parent_cpu = _pin_parent(slots, topo) if args.layout == "physical" else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cps = {float(c) for c in args.checkpoints.split(",") if c}
    if args.checkpoint_every > 0:                # up to 60 days (or up to the time limit)
        horizon = args.max_time if args.max_time > 0 else 60 * 86400.0
        cps |= {round(k * args.checkpoint_every, 6) for k in range(1, int(horizon / args.checkpoint_every) + 1)}
    cfg = {"max_time": args.max_time, "checkpoints": sorted(cps),
           "mem_gb": args.mem_gb, "M": args.M, "save_path": args.save_path, "ref_run": args.ref_run,
           "local_mempolicy": args.layout == "physical"}
    man_path = manifest_path(args.set)
    man = json.load(open(man_path)) if man_path.exists() else {}
    grids, yors = args.grids.split(","), args.yors.split(",")
    man_set = args.set
    if man_set in man.get("sets", {}):
        n_per = man["sets"][man_set]["n_per_yor"]
    else:   # not in the manifest: use the instance count on disk
        n_per = min(len(list((set_dir(args.set) / g / f"YOR{y}").glob("problem_*"))) for g in grids for y in yors)
    n = min(args.n or n_per, n_per)
    tr = args.tr == "on"

    pids_map, pids_meta = None, None
    if args.pids_file:
        pids_map = load_pids_file(args.pids_file)
        used = {(_norm_grid(g), _norm_yor(y)): select_pids(g, y, n, pids_map) for g in grids for y in yors}
        pids_meta = {"path": str(Path(args.pids_file).resolve()),
                     "sha256": hashlib.sha256(open(args.pids_file, "rb").read()).hexdigest(),
                     "n_listed": sum(len(v) for v in pids_map.values()),
                     "n_used": {f"{g}/{y}": len(v) for (g, y), v in used.items()},
                     "n_out_of_range": sum(1 for (g, y), v in pids_map.items() if (g, y) in used
                                           for p in v if not 1 <= p <= n),
                     "domains_not_selected": sorted(f"{g}/{y}" for g, y in pids_map if (g, y) not in used)}
        print(f"--pids_file: using {sum(pids_meta['n_used'].values())} of {pids_meta['n_listed']} listed instances", flush=True)

    tasks, aliases = build_tasks(args.set, grids, yors, n, algos, args.tps.split(","), tr, pids_map, args.access)
    res_path = out_dir / "results.jsonl"
    done = load_done(res_path)
    other = sorted({r.get("access", "exit") for r in done.values()} - {args.access})
    if other:     # never mix rows of different access rules in one file
        sys.exit(f"{res_path} has rows of another access rule ({', '.join(other)}); use a different --out_dir for --access {args.access}")
    # resume: solve again if the instance file changed or the h_d implementation differs
    todo = pending_units(tasks, done, args.repeat, args.rerun_invalid)
    n_units = len(tasks) * args.repeat

    meta = {"started": time.strftime("%F %T"), "args": vars(args), "n_tasks": len(tasks), "repeat": args.repeat,
            "n_units": n_units, "n_alias": len(aliases), "n_todo": len(todo), "git": _sh("git rev-parse HEAD"),
            "git_dirty": _sh("git status --porcelain psrp"), "uptime": _sh("uptime"),
            "python": sys.version.split()[0], "memavail_gb": round(_mem_available_gb(), 1),
            "problems_manifest_created": man.get("created"), "pids_file": pids_meta,
            "layout": args.layout, "k": len(slots), "slots": slots, "admission": admission,
            "affinity_parent": affinity0, "parent_cpu": parent_cpu,
            "free_g": _sh("free -g"), "numactl_hardware": _sh("numactl --hardware")}
    with open(out_dir / f"meta_{time.strftime('%Y%m%d_%H%M%S')}.json", "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f"tasks {len(tasks)} x repeat {args.repeat} (reused rows {len(aliases)}), units to do {len(todo)}, "
          f"slots {len(slots)} ({args.layout}: {[s['core'] for s in slots]})", flush=True)

    stop = threading.Event()
    threading.Thread(target=monitor, args=(out_dir, stop), daemon=True).start()
    ctx = __import__("multiprocessing").get_context("fork")
    q = ctx.Queue()
    slot_of = {s["core"]: s for s in slots}
    free = [s["core"] for s in slots]
    running = {}
    n_done = 0
    blocked = False
    with open(res_path, "a") as fout:
        last_kick = 0.0
        while todo or running:
            if running and _mem_available_gb() < args.emergency_gb and time.time() - last_kick > 5:
                def _rss_of(pp):
                    try:
                        return int(open(f"/proc/{pp.pid}/statm").read().split()[1])
                    except OSError:
                        return 0
                big = max(running.values(), key=lambda v: _rss_of(v[0]))
                os.kill(big[0].pid, signal.SIGUSR1)
                last_kick = time.time()
            while todo and free:
                if _mem_available_gb() <= args.min_free_gb:
                    if not blocked:
                        print(f"[{time.strftime('%H:%M:%S')}] MemAvailable <= {args.min_free_gb} GiB: waiting to start new tasks "
                              f"({len(running)} running)", flush=True)
                    blocked = True
                    break
                blocked = False
                core = free.pop(0)
                task = todo.pop(0)
                sl = dict(slot_of[core], n_running=len(running) + 1)
                pr = ctx.Process(target=run_task, args=(task, sl, cfg, q), daemon=True)
                pr.start()
                running[core] = (pr, task, time.time(), sl)
            try:
                rec = q.get(timeout=2.0)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done[row_key(rec)] = rec
                n_done += 1
                if n_done % 50 == 0 or rec["status"] != "solved":
                    print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{n_units} {rec['grid']} YOR{rec['yor']} "
                          f"p{rec['pid']} {rec['algo']} tp{rec['tp']} rep{rec['rep']}: {rec['status']} "
                          f"{rec['elapsed_s']:.1f}s nodes {rec['nodes']} rss {rec['peak_rss_mb']}MB", flush=True)
            except Exception:  # noqa: BLE001
                pass
            for core, (pr, task, ts, sl) in list(running.items()):
                if not pr.is_alive():
                    pr.join()
                    running.pop(core)
                    free.append(core)
                    if pr.exitcode not in (0, None):
                        rec = dict(task)
                        rec.update(_placement(sl))
                        rec.update({"rep": task.get("rep", 0), "status": f"crashed_{pr.exitcode}",
                                    "elapsed_s": round(time.time() - ts, 1), "hd_impl": algo_impl(task["algo"]),
                                    "h_mode": algo_h_mode(task["algo"])})
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
        # write copied rows (per rep)
        for src, t in aliases:
            for rep in range(args.repeat):
                r = done.get(src + (rep,))
                prev = done.get(row_key(dict(t, rep=rep)))
                if r is None or (prev is not None and _is_current(prev, t)
                                 and not (args.rerun_invalid and is_invalid(prev))):
                    continue
                rec = dict(r)
                rec.update({k: t[k] for k in ("tp",)})
                rec["reused_from"] = {"tp": src[4]}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stop.set()
    print("RUN DONE", flush=True)


if __name__ == "__main__":
    main()

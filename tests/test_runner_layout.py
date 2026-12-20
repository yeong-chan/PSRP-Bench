"""Runner tests: slot placement, instance lists, repeat/resume units, memory admission. No long searches.

    taskset -c 0-15 python -m tests.test_runner_layout
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import psrp.runner as rv   # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="test_runner_layout_"))


# -- --pids_file --
def test_pids_file():
    """JSON dict, JSON list and CSV lists read identically; build_tasks keeps only listed instances."""
    want = {("10X10", "0.7"): {1, 2, 3}, ("15X10", "0.5"): {4}}
    files = {
        "dict.json": json.dumps({"10X10": {"0.7": [1, 2, 3]}, "15x10": {"YOR0.50": [4]}}),
        "list.json": json.dumps([{"grid": "10X10", "yor": "0.7", "pid": 1, "algo": "astar"},
                                 {"grid": "10X10", "yor": 0.7, "pid": 2}, {"grid": "10X10", "yor": "0.70", "pid": 3},
                                 {"grid": "15X10", "yor": "0.5", "pid": 4}, {"grid": "10X10", "yor": "0.7", "pid": 3}]),
        "hdr.csv": "pid,grid,yor\n1,10X10,0.7\n2,10X10,0.7\n\n3,10x10,YOR0.7\n4,15X10,0.5\n",
        "nohdr.csv": "10X10,0.7,1\n10X10,0.7,2\n10X10,0.7,3\n15X10,0.5,4\n",
    }
    for name, text in files.items():
        p = TMP / name
        p.write_text(text)
        got = rv.load_pids_file(p)
        assert got == want, (name, got)
    pm = rv.load_pids_file(TMP / "dict.json")
    assert rv.select_pids("10X10", "0.7", 100, pm) == [1, 2, 3]
    assert rv.select_pids("10X10", "0.7", 2, pm) == [1, 2]          # intersection with --n
    assert rv.select_pids("20X10", "0.7", 100, pm) == []            # domain not in the list
    assert rv.select_pids("10X10", "0.3", 5, None) == [1, 2, 3, 4, 5]
    # build tasks from dev instance files (no search)
    tasks, aliases = rv.build_tasks("dev", ["10X10", "15X10", "20X10"], ["0.5", "0.7"], 100,
                                    ["astar", "astar_h0"], ["inf", "600"], True, pm)
    doms = {(t["grid"], t["yor"], t["pid"]) for t in tasks} | {(t["grid"], t["yor"], t["pid"]) for _, t in aliases}
    assert doms == {("10X10", "0.7", 1), ("10X10", "0.7", 2), ("10X10", "0.7", 3), ("15X10", "0.5", 4)}, doms
    assert len(tasks) + len(aliases) == 4 * 2 * 2
    assert all(t["set"] == "dev" and len(t["file_sha"]) == 16 for t in tasks)
    print(f"  4 formats identical, dev tasks {len(tasks)} + reused rows {len(aliases)} (4 instances x 2 algorithms x 2 TP)")


# -- physical core selection --
def _fake_sysfs(root, n_sock=2, n_core=4):
    """Fake sysfs: 2 sockets x 4 cores x 2 threads; logical CPUs c and c + 8 are siblings."""
    n = n_sock * n_core
    cpus = range(2 * n)
    for c in cpus:
        t = root / "cpu" / f"cpu{c}" / "topology"
        t.mkdir(parents=True)
        base = c % n
        (t / "thread_siblings_list").write_text(f"{base},{base + n}\n")
        (t / "physical_package_id").write_text(f"{base // n_core}\n")
    (root / "cpu" / "online").write_text(f"0-{2 * n - 1}\n")
    for s in range(n_sock):
        nd = root / "node" / f"node{s}"
        nd.mkdir(parents=True)
        lo, hi = s * n_core, s * n_core + n_core - 1
        (nd / "cpulist").write_text(f"{lo}-{hi},{lo + n}-{hi + n}\n")
        (nd / "meminfo").write_text(
            f"Node {s} MemTotal:       65636684 kB\nNode {s} MemFree:        {50 * 2 ** 20} kB\n"
            f"Node {s} Active(file):     {1 * 2 ** 20} kB\nNode {s} Inactive(file):  {2 * 2 ** 20} kB\n"
            f"Node {s} SReclaimable:     {1 * 2 ** 20} kB\nNode {s} HugePages_Total:     0\n")


def _check_physical(slots, topo):
    phys = [(topo[s["core"]]["socket"], topo[s["core"]]["phys_core"]) for s in slots]
    assert len(phys) == len(set(phys)), "same physical core chosen twice"
    cores = {s["core"] for s in slots}
    for s in slots:
        assert not (set(topo[s["core"]]["siblings"]) - {s["core"]}) & cores, "siblings are both slots"
        assert s["sibling_idle_by_construction"] is True


def test_physical_selection():
    """Physical layout never picks two siblings; socket limits, per-socket count, K cap and socket alternation hold."""
    fake = TMP / "sys"
    _fake_sysfs(fake)
    topo = rv.read_topology(fake)
    assert len(topo) == 16 and topo[9] == {"siblings": [1, 9], "phys_core": 1, "socket": 0, "numa_node": 0}, topo[9]
    assert topo[12]["socket"] == 1 and topo[12]["numa_node"] == 1 and topo[12]["phys_core"] == 4
    sel = lambda **kw: [s["core"] for s in rv.select_slots(topo, kw.pop("cand", range(16)), **kw)]
    s_all = rv.select_slots(topo, range(16), "physical")
    _check_physical(s_all, topo)
    assert [s["core"] for s in s_all] == [0, 4, 1, 5, 2, 6, 3, 7]           # sockets alternate
    assert sel(layout="physical", sockets=[0]) == [0, 1, 2, 3]
    assert sel(layout="physical", sockets=[1], per_socket=2) == [4, 5]
    assert sel(layout="physical", per_socket=2) == [0, 4, 1, 5]
    assert sel(layout="physical", max_concurrent=3) == [0, 4, 1]
    # candidates 8, 9, 10, 11, 1 -> one per physical core: 8, 1, 10, 11 (of siblings 1 and 9 only the lower, 1)
    s_hi = rv.select_slots(topo, [8, 9, 10, 11, 1], "physical")
    _check_physical(s_hi, topo)
    assert [s["core"] for s in s_hi] == [8, 1, 10, 11], s_hi
    # logical: keeps --cores order; false when a sibling is also a slot
    s_log = rv.select_slots(topo, [3, 0, 8, 5], "logical")
    assert [s["core"] for s in s_log] == [3, 0, 8, 5]
    idle = {s["core"]: s["sibling_idle_by_construction"] for s in s_log}
    assert idle == {3: True, 0: False, 8: False, 5: True}, idle
    assert sel(layout="logical", cand=[3, 0, 8, 5], max_concurrent=2) == [3, 0]
    assert sel(layout="logical", cand=[0, 1, 2, 4, 5, 6], per_socket=2) == [0, 1, 4, 5]
    assert sel(layout="logical", cand=[0, 4, 8, 12], sockets=[1]) == [4, 12]
    # this machine: exact values are checked only for 2 sockets x 12 cores x 2 threads (siblings i, i + 24)
    real = rv.read_topology()
    s_real = rv.select_slots(real, sorted(real), "physical")
    _check_physical(s_real, real)
    msg = f"this machine: logical {len(real)}, physical slots {len(s_real)}"
    if len(real) == 48 and real[0]["siblings"] == [0, 24]:
        p8 = [s["core"] for s in rv.select_slots(real, sorted(real), "physical", [0, 1], 4)]
        assert p8 == [0, 12, 1, 13, 2, 14, 3, 15], p8
        assert [s["core"] for s in rv.select_slots(real, sorted(real), "physical", [0], 4)] == [0, 1, 2, 3]
        r1 = rv.select_slots(real, range(40), "logical")      # 40 workers on logical CPUs 0-39
        assert [s["core"] for s in r1 if s["sibling_idle_by_construction"]] == list(range(16, 24))
        msg += ", slots 0,12,1,13,2,14,3,15 / socket 0 only 0-3 / sibling-free cores 16-23 for 40 workers"
    print(f"  fake sysfs, 16 logical CPUs: socket alternation, limits, per-socket count, K cap, sibling exclusion checked. {msg}")


# -- memory admission --
def _slots(nodes):
    return [{"core": i, "numa_node": n} for i, n in enumerate(nodes)]


def _ok(kept, mem, memavail, node_avail, reserve=10.0, node_reserve=5.0):
    per = 1.05 * mem
    if kept and len(kept) * per > memavail - reserve + 1e-9:   # zero slots is always allowed (the runner then stops)
        return False
    for nd, av in node_avail.items():
        k = sum(1 for s in kept if s["numa_node"] == nd)
        if k and k * per > av - node_reserve + 1e-9:     # nodes without slots are not checked
            return False
    return True


def test_admission():
    """Admission drops slots until the global and per-node inequalities hold; node meminfo is parsed."""
    p8 = _slots([0, 1, 0, 1, 0, 1, 0, 1])
    # 8 x 12.6 = 100.8 <= 111 - 10, per node 50.4 <= 58 - 5
    kept, info = rv.admit(p8, 12, 111.0, {0: 58.0, 1: 58.0})
    assert len(kept) == 8 and not info["reduced"] and info["global_need_gb"] == 100.8, info
    # global violation: MemAvailable 100 -> floor(90 / 12.6) = 7, last slot (node 1) dropped first
    kept, info = rv.admit(p8, 12, 100.0, {0: 60.0, 1: 60.0})
    assert len(kept) == 7 and info["removed"] == [{"core": 7, "numa_node": 1, "reason": "global"}], info
    # node violation: node 1 has 50 -> 4 x 12.6 = 50.4 > 45 -> drop one on node 1, leaving 3
    kept, info = rv.admit(p8, 12, 115.0, {0: 60.0, 1: 50.0})
    assert len(kept) == 7 and info["per_node"] == {"0": 4, "1": 3} and info["removed"][0]["reason"] == "node1", info
    # boundary: equality is accepted
    kept, _ = rv.admit(_slots([0, 0]), 10, 10.0 + 21.0, {0: 5.0 + 21.0})
    assert len(kept) == 2
    kept, info = rv.admit(_slots([0, 0]), 10, 10.0 + 20.9, {0: 100.0})
    assert len(kept) == 1, info
    # no node info: node check skipped; far too little memory: zero slots
    kept, _ = rv.admit(p8, 12, 1000.0, {})
    assert len(kept) == 8
    kept, info = rv.admit(p8, 12, 15.0, {0: 60.0, 1: 60.0})
    assert kept == [] and info["k_admitted"] == 0
    # random: both inequalities always hold; admitted + removed = requested
    rng = random.Random(3)
    for _ in range(500):
        nodes = [rng.choice([0, 1, 2]) for _ in range(rng.randint(1, 24))]
        mem = rng.choice([1, 4, 8, 12, 16])
        memavail = rng.uniform(5, 130)
        node_avail = {n: rng.uniform(2, 65) for n in (0, 1, 2) if rng.random() < 0.9}
        kept, info = rv.admit(_slots(nodes), mem, memavail, node_avail)
        assert _ok(kept, mem, memavail, node_avail), (nodes, mem, memavail, node_avail, info)
        assert info["k_requested"] == len(nodes) and info["k_admitted"] == len(kept)
        assert len(kept) + len(info["removed"]) == len(nodes)
    # per-slot mem_node is counted: K = 4, cores 0-3 (node 0), memory on nodes 0,0,1,1
    ref4 = rv.assign_mem_nodes(_slots([0, 0, 0, 0]), "0,0,1,1")
    kept, info = rv.admit(ref4, 24, 116.0, {0: 56.5, 1: 58.0})       # per node 2 x 25.2 = 50.4 <= 51.5, 53; global 100.8 <= 106
    assert len(kept) == 4 and info["per_node"] == {"0": 2, "1": 2} and not info["reduced"], info
    kept, info = rv.admit(_slots([0, 0, 0, 0]), 24, 116.0, {0: 56.5, 1: 58.0})   # all local: two dropped on node 0
    assert len(kept) == 2 and info["per_node"] == {"0": 2} and [r["reason"] for r in info["removed"]] == ["node0", "node0"], info
    kept, info = rv.admit(ref4, 24, 116.0, {0: 56.5, 1: 40.0})        # node 1 has 40 -> drop the node 1 slot (core 3)
    assert [s["core"] for s in kept] == [0, 1, 2] and info["removed"] == [{"core": 3, "numa_node": 1, "reason": "node1"}], info
    # node meminfo parsing (fake sysfs: MemFree 50 + Active(file) 1 + Inactive(file) 2 + SReclaimable 1 = 54 GiB)
    fake = TMP / "sys"
    if not fake.exists():
        _fake_sysfs(fake)
    na = rv.node_avail_gb(fake)
    assert na == {0: 54.0, 1: 54.0}, na
    real = rv.node_avail_gb()
    print(f"  example, global, node, boundary and 500 random cases pass. Node availability on this machine "
          f"{ {k: round(v, 1) for k, v in real.items()} } GiB, MemAvailable {rv._mem_available_gb():.1f} GiB")


# -- repeat and resume --
def _task(pid, algo="astar", grid="10X10", yor="0.3", sha="s"):
    return {"set": "dev", "grid": grid, "yor": yor, "pid": pid, "algo": algo, "tp": "inf", "tr": True,
            "file_sha": f"{sha}{pid}"}


def test_repeat_resume():
    """Resume works per (task, rep): old rows count as rep 0, stale rows rerun, invalid rows only with --rerun_invalid."""
    t3 = lambda **kw: _task(3, grid="20X10", yor="0.7", **kw)
    t4 = lambda **kw: _task(4, algo="astar_h0", **kw)
    tasks = [_task(1), _task(2), t3(), t4()]
    # empty results: 4 tasks x 3 reps = 12, rep first, then LPT within a rep (20x10 0.7 first)
    todo = rv.pending_units(tasks, {}, repeat=3)
    assert len(todo) == 12 and [u["rep"] for u in todo] == [0] * 4 + [1] * 4 + [2] * 4
    assert todo[0]["pid"] == 3 and todo[4]["pid"] == 3
    # old row (no rep field) = rep 0
    old = dict(_task(1), status="solved", hd_impl="dom")
    assert rv.row_key(old) == ("10X10", "0.3", 1, "astar", "inf", 0)
    rows = [old,
            dict(_task(1), rep=1, status="solved", hd_impl="dom"),
            dict(_task(2), rep=0, status="mem_pressure", hd_impl="dom"),              # invalid
            dict(_task(2), rep=1, status="crashed_1", hd_impl="dom"),                 # invalid
            dict(t3(), rep=0, status="time_limit", hd_impl="legacy"),                 # different h_d implementation -> rerun
            dict(t4(), rep=0, status="solved", hd_impl=None),                         # astar_h0: hd_impl null
            dict(t4(sha="old"), rep=1, status="solved", hd_impl=None)]                # instance file changed -> rerun
    res = TMP / "results.jsonl"
    res.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    done = rv.load_done(res)
    assert len(done) == 7
    keys = lambda us: sorted((u["pid"], u["rep"]) for u in us)
    assert keys(rv.pending_units(tasks, done, repeat=1)) == [(3, 0)]
    assert keys(rv.pending_units(tasks, done, repeat=2)) == [(3, 0), (3, 1), (4, 1)]
    assert keys(rv.pending_units(tasks, done, repeat=2, rerun_invalid=True)) == [(2, 0), (2, 1), (3, 0), (3, 1), (4, 1)]
    # the last row of a key wins: a valid row after an invalid one means finished
    with open(res, "a") as f:
        f.write(json.dumps(dict(_task(2), rep=0, status="solved", hd_impl="dom")) + "\n")
    done = rv.load_done(res)
    assert keys(rv.pending_units(tasks, done, repeat=2, rerun_invalid=True)) == [(2, 1), (3, 0), (3, 1), (4, 1)]
    assert rv.is_invalid({"status": "crashed_-9"}) and rv.is_invalid({"status": "hard_timeout"})
    assert not rv.is_invalid({"status": "mem_limit"}) and not rv.is_invalid({"status": "time_limit"})
    print("  (task, rep) units, old rows as rep 0, sha/hd_impl mismatch rerun, --rerun_invalid, last row wins, rep-first order")


# -- short run --
def _run(out, repeat, pids_file):
    cmd = [sys.executable, "-m", "psrp.runner", "--set", "dev", "--grids", "10X10", "--yors", "0.3",
           "--pids_file", str(pids_file), "--algos", "astar", "--layout", "physical", "--max_concurrent", "1",
           "--mem_gb", "2", "--max_time", "20", "--checkpoints", "1", "--repeat", str(repeat), "--out_dir", str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_short_run():
    """One short physical-layout run writes rep 0 and 1 with placement fields; rerun adds nothing; --repeat 3 adds rep 2."""
    pf = TMP / "one.json"
    pf.write_text(json.dumps({"10X10": {"0.3": [1]}}))
    out = TMP / "run"
    _run(out, 2, pf)
    rows = [json.loads(x) for x in open(out / "results.jsonl") if x.strip()]
    assert sorted(r["rep"] for r in rows) == [0, 1], rows
    for r in rows:
        assert r["status"] == "solved" and r["pid"] == 1 and r["h_mode"] == "hd" and r["hd_impl"] == "dom"
        for k in ("core", "phys_core", "socket", "numa_node", "siblings", "sibling_idle_by_construction", "n_running",
                  "loadavg_start", "loadavg_end", "load_start", "load_end", "sibling_busy", "mempolicy_local"):
            assert k in r, k
        assert r["sibling_idle_by_construction"] is True and r["n_running"] == 1 and r["mempolicy_local"] is True
        assert len(r["loadavg_start"]) == 3 and r["core"] not in r["siblings"]
    assert rows[0]["J"] == rows[1]["J"] and rows[0]["nodes"] == rows[1]["nodes"]
    metas = sorted(out.glob("meta_*.json"))
    meta = json.load(open(metas[-1]))
    assert meta["k"] == 1 and meta["admission"]["enabled"] and meta["pids_file"]["n_used"] == {"10X10/0.3": 1}
    stdout = _run(out, 2, pf)                       # same command: no new rows
    rows2 = [x for x in open(out / "results.jsonl") if x.strip()]
    assert len(rows2) == 2 and "units to do 0" in stdout, stdout
    time.sleep(1.1)                                 # keep meta file names (second resolution) distinct
    _run(out, 3, pf)                                # adds only rep 2
    rows3 = [json.loads(x) for x in open(out / "results.jsonl") if x.strip()]
    assert sorted(r["rep"] for r in rows3) == [0, 1, 2], [r["rep"] for r in rows3]
    r = rows[0]
    print(f"  2 rows -> rerun 2 -> --repeat 3 gives 3. placement core {r['core']} phys {r['phys_core']} socket {r['socket']} "
          f"node {r['numa_node']} siblings {r['siblings']} sibling_busy {r['sibling_busy']} J {r['J']}")


# -- per-slot memory nodes --
def _numa_pages_of_self():
    """Per-node page counts of anonymous mappings from /proc/self/numa_maps."""
    out = {}
    try:
        for line in open("/proc/self/numa_maps"):
            if "anon=" not in line and "heap" not in line:
                continue
            for tok in line.split():
                if tok.startswith("N") and "=" in tok and tok[1:].split("=")[0].isdigit():
                    nd, n = tok[1:].split("=")
                    out[int(nd)] = out.get(int(nd), 0) + int(n)
    except OSError:
        pass
    return out


def _child_mempolicy_probe(node, conn):
    """Child: set MPOL_PREFERRED(node), read the policy, touch 256 MiB and see where it landed, reset to default."""
    import ctypes
    res = {"set": rv._set_preferred_mempolicy(node), "get": rv._get_mempolicy()}
    before = _numa_pages_of_self()
    buf = ctypes.create_string_buffer(256 * 2 ** 20)
    ctypes.memset(buf, 1, len(buf))
    after = _numa_pages_of_self()
    res["delta"] = {nd: after.get(nd, 0) - before.get(nd, 0) for nd in set(before) | set(after)}
    res["reset"] = rv._set_local_mempolicy()
    res["get_after_reset"] = rv._get_mempolicy()
    del buf
    conn.send(res)
    conn.close()


def test_mem_nodes():
    """--mem_nodes parsing, admission by mem_node, and (on Linux) real MPOL_PREFERRED placement in a child process."""
    base = [{"core": c, "numa_node": 0, "siblings": [c + 24], "phys_core": c, "socket": 0} for c in range(4)]
    got = rv.assign_mem_nodes(base, "0,0,1,1")
    assert [s["mem_node"] for s in got] == [0, 0, 1, 1] and [s["core"] for s in got] == [0, 1, 2, 3]
    assert all("mem_node" not in s for s in base), "the input slots must not be modified"
    assert [s["mem_node"] for s in rv.assign_mem_nodes(base, None)] == [0, 0, 0, 0]
    assert [s["mem_node"] for s in rv.assign_mem_nodes(base, "")] == [0, 0, 0, 0]
    assert [rv.mem_node_of(s) for s in base] == [0, 0, 0, 0] and rv.mem_node_of(got[3]) == 1
    for bad in ("0,0,1", "0,0,1,1,1", "0,a,1,1"):
        try:
            rv.assign_mem_nodes(base, bad)
            raise AssertionError(f"{bad!r} was accepted")
        except ValueError:
            pass
    # apply_slot_mempolicy leaves logical layout alone; the admission record counts mem_node
    assert rv.apply_slot_mempolicy(got[3], False) == (None, None)
    _, info = rv.admit(got, 24, 116.0, {0: 56.5, 1: 58.0})
    assert info["per_node"] == {"0": 2, "1": 2}, info
    # real policy and page placement in a child (Linux x86_64/aarch64; a remote node if there are two or more)
    nodes = sorted(rv.node_avail_gb())
    if not nodes or rv._get_mempolicy() is None:
        print("  (mempolicy is not readable on this machine; syscall test skipped)")
        return
    my_node = rv._cpu_info(rv.read_topology(), sorted(os.sched_getaffinity(0))[0])["numa_node"]
    target = next((n for n in nodes if n != my_node), nodes[0])
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    pr = ctx.Process(target=_child_mempolicy_probe, args=(target, child))
    pr.start()
    res = parent.recv() if parent.poll(30) else None
    pr.join(5)
    assert res is not None, "child did not answer"
    assert res["set"] is True, res
    assert res["get"] == (rv.MPOL_PREFERRED, [target]), res
    assert res["reset"] is True and res["get_after_reset"] is not None and res["get_after_reset"][0] == rv.MPOL_DEFAULT, res
    d = res["delta"]
    tot = sum(v for v in d.values() if v > 0)
    frac = d.get(target, 0) / tot if tot else 0.0
    assert tot >= 256 * 2 ** 20 // 4096 * 0.9, d
    assert frac >= 0.9, f"fraction of pages on preferred node {target}: {frac:.3f} (own node {my_node}): {d}"
    print(f"  --mem_nodes parsing and mem_node admission counts checked. Child MPOL_PREFERRED({target}) set and read OK, of 256 MiB "
          f"{frac:.1%} on node {target} (own CPU node {my_node}), MPOL_DEFAULT reset OK")


def run_all_tests():
    tests = [("T1 --pids_file formats, task restriction", test_pids_file),
             ("T2 physical core selection (sibling exclusion, sockets, K)", test_physical_selection),
             ("T3 memory admission arithmetic", test_admission),
             ("T4 repeat and resume units (task, rep)", test_repeat_resume),
             ("T5 short run (physical, --repeat, resume)", test_short_run),
             ("T6 per-slot memory nodes (--mem_nodes, MPOL_PREFERRED)", test_mem_nodes)]
    passed = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                fn()
                print(f"[PASS] {name} ({time.time() - t0:.0f} s)")
                passed += 1
            except Exception:
                print(f"[FAIL] {name} ({time.time() - t0:.0f} s)")
                traceback.print_exc()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"Results: {passed} passed, {len(tests) - passed} failed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

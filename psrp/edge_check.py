"""Sampled check of the proved properties of the heuristic h on edges of the search graph (development set only).

Counts violations of: P1 consistency, P2 non-target relocation/TR bound h(s') >= h(s) - M, P3 target-move bounds,
P4 h(goal) = 0, P5 admissibility h(s0) <= C* (C* from the reference A*, own A*, or an h_0-A* independent of h),
P6 early-exit bound (target can leave in one move: M + min(d_min, M+1) <= h <= M + d_min), and dom = legacy h values.
States come from the root, the optimal path, A* expansions and random walks; children are sampled per action type.

    python -m psrp.edge_check --workers 16 --out_dir results/<run>
    python -m psrp.edge_check --summarize_only --out_dir results/<run>
Output: results.jsonl (one row per instance x condition), summary.json, summary.md, meta.json.
"""
import argparse
import gzip
import hashlib
import heapq
import json
import os
import platform
import random
import resource
import socket
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from datetime import datetime

from psrp.game_state import GameState
from psrp.problem_loader import load_instance
from psrp.solver import HeuristicTimeout, SearchSolver

SENT = 999999            # heuristic() value meaning unreachable
EPS = 1e-9
DOMAINS = [(g, y) for g in ("10X10", "15X10", "20X10") for y in ("0.3", "0.5", "0.7")]
EDGE_TYPES = ("reloc", "tr", "tgt", "tgt_goal")
SOURCES = ("root", "path", "astar", "walk")
REF_RESULTS = {tp: "results/dev/baseline_runs.jsonl.gz" for tp in ("inf", "600", "400")}

# Record expanded states: solve() calls get_possible_moves() once per expanded node.
_REC = None
_orig_gpm = GameState.get_possible_moves


def _gpm_recording(self):
    if _REC is not None:
        _REC.append(self)
    return _orig_gpm(self)


GameState.get_possible_moves = _gpm_recording


def tp_value(tp: str) -> float:
    return float("inf") if tp == "inf" else float(tp)


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def blocks_repr(state):
    return [[b.x, b.y, b.w, b.h, b.weight, int(b.is_target)] + ([] if b.shape is None else [list(map(list, b.shape))])
            for b in state.blocks]


def at_blocked_exit(s) -> bool:
    """Polyomino target at the exit origin with a blocked lane (not solved); always False for rectangles."""
    if s.yard is None or s.is_solved():
        return False
    t = s.blocks[s.get_target_index()]
    return t.shape is not None and (t.x, t.y) in s.yard.exit_table(t.offsets())


def lane_target(s) -> bool:
    """Target is a polyomino, so a non-target move (clearing the lane) can solve the state."""
    return s.yard is not None and s.blocks[s.get_target_index()].shape is not None


def edge_type(parent, child) -> str:
    if child.move_type == "TR":
        return "tr"
    i = child.last_moved_block_index
    if child.blocks[i].is_target:
        return "tgt_goal" if child.is_solved() else "tgt"
    return "reloc"


def action_repr(parent, child):
    i = child.last_moved_block_index
    pb = parent.blocks[i]
    a = {"type": child.move_type, "block_index": i, "from": [pb.x, pb.y],
         "kappa": child.move_count - parent.move_count,
         "d": child.total_distance - parent.total_distance}
    if child.move_type != "TR":
        cb = child.blocks[i]
        a["to"] = [cb.x, cb.y]
    return a


def indep_search(initial, M, gw, node_limit, time_limit, gen_limit):
    """Independent C* check with A* on the trivial admissible heuristic h_0 (does not use h_d); re-expansion allowed.

    h_0 = 0 at the goal, else M + remaining columns to the exit (general yards: M + geodesic distance).
    UB: when the target can leave in one move, g + M + d_min. Prune children if g + prune_gap >= UB.
    Stops when min OPEN f >= UB (C* = UB); on a limit, LB = min OPEN f <= C*.
    Returns dict(status, C, LB, UB, expanded, generated)."""
    t0 = time.time()
    INF = float("inf")
    yard = initial.yard
    h0_sv = SearchSolver(gw, initial.h, M=M, heuristic_mode="h0", yard=yard) if yard is not None else None
    prune_gap = 2 * M + 1 if yard is None else M + 1

    def h0(s):
        if h0_sv is not None:
            return h0_sv._heuristic_h0(s)
        t = s.blocks[s.get_target_index()]
        return 0.0 if t.x + t.w == gw else M + (gw - t.w - t.x)

    UB = INF
    cnt = 0
    heap = [(h0(initial), 0.0, cnt, initial)]
    # state_key: get_hash for the exit rule; layout + accessible blocks for the last rule
    best = {initial.state_key(): 0.0}
    expanded = gen = 0
    while heap:
        f, g, _, s = heapq.heappop(heap)
        if f >= UB:
            return {"status": "solved", "C": UB, "LB": UB, "UB": UB, "expanded": expanded, "generated": gen}
        k = s.state_key()
        if g > best.get(k, INF):
            continue                                   # stale entry
        if expanded >= node_limit or gen >= gen_limit or time.time() - t0 > time_limit:
            st = "node_limit" if expanded >= node_limit else ("gen_limit" if gen >= gen_limit else "time_limit")
            return {"status": st, "C": None, "LB": f, "UB": None if UB == INF else UB,
                    "expanded": expanded, "generated": gen}
        expanded += 1
        ti = s.get_target_index()
        ex = [r[2] for r in s.exit_items(ti, s._get_reachable_positions(ti))]
        if ex and ti in s.movable_block_indices():
            UB = min(UB, g + M + min(ex))
        if g + prune_gap >= UB:
            continue
        for c in _orig_gpm(s):
            gc = M * c.move_count + c.total_distance
            if c.is_solved():
                UB = min(UB, gc)
                continue
            kc = c.state_key()
            if gc < best.get(kc, INF):
                fc = gc + h0(c)
                if fc >= UB:
                    continue
                best[kc] = gc
                cnt += 1
                gen += 1
                c.parent = None          # no path needed; drop parent chain to save memory
                heapq.heappush(heap, (fc, gc, cnt, c))
    if UB < INF:
        return {"status": "solved", "C": UB, "LB": UB, "UB": UB, "expanded": expanded, "generated": gen}
    return {"status": "exhausted", "C": None, "LB": INF, "UB": None, "expanded": expanded, "generated": gen}


class Counter:
    """Per-task tallies: checks[prop], viol[prop], eq[prop], edges[src][type]."""

    def __init__(self):
        self.edges = {s: {t: 0 for t in EDGE_TYPES} for s in SOURCES}
        self.children_total = {t: 0 for t in EDGE_TYPES}
        self.checks = defaultdict(int)
        self.viol = defaultdict(int)
        self.eq = defaultdict(int)
        self.examples = []
        self.states = {s: 0 for s in SOURCES}
        self.states_inf = 0
        self.children_inf = 0
        self.exit = {"states": 0, "exact": 0, "dmin_max": 0, "dmin_gt_M1": 0,
                     "inexact_allowed": 0}
        self.goal_raw = defaultdict(int)          # distribution of raw heuristic(goal), string keys

    def check(self, prop, ok, example=None, eq=None):
        self.checks[prop] += 1
        if not ok:
            self.viol[prop] += 1
            if example is not None and len(self.examples) < 8:
                ex = dict(example)
                ex["property"] = prop
                self.examples.append(ex)
        if eq:
            self.eq[prop] += 1


def run_task(task, cfg):
    global _REC
    t_start = time.time()
    M = float(task["M"])
    tp = tp_value(task["tp"])
    tr = bool(task["tr"])
    gw, gh, blocks, yard = load_instance(task["path"])     # yard is None except on general yards
    access = task.get("access", "exit")                    # access rule
    cnt = Counter()
    row = {k: task[k] for k in ("grid", "yor", "pid", "M", "tp", "tr", "file_sha")}
    if access != "exit":
        row["access"] = access
    base_ex = {"problem": task["path"], "grid": task["grid"], "yor": task["yor"], "pid": task["pid"],
               "M": M, "tp": task["tp"], "tr": tr, "ti": True}

    sv = SearchSolver(gw, gh, M=M, yard=yard)           # hd_impl="dom" (default)
    if not sv._is_physically_possible(blocks, tp):
        row.update(status="infeasible", elapsed_s=round(time.time() - t_start, 3))
        return row
    initial = GameState(blocks, gw, gh, transporter=tp, temp_retrieve=tr, ti_enabled=True,
                        move_type="Initial", yard=yard, access=access)

    # 1. Own A* (record expanded states, C* and optimal path)
    _REC = []
    path = sv.solve(blocks, algo="astar", transporter=tp, temp_retrieve=tr, ti_enabled=True,
                    node_limit=cfg.astar_nodes, time_limit=cfg.astar_time, access=access)
    expanded = _REC
    _REC = None
    a_stats = dict(sv.stats)
    astar_info = {"status": a_stats.get("status"), "nodes": a_stats.get("nodes"),
                  "expanded_recorded": len(expanded), "C": None, "moves": None, "dist": None}
    if path:
        last = path[-1]
        astar_info.update(C=M * last.move_count + last.total_distance, moves=last.move_count,
                          dist=last.total_distance)
    # _h_cache holds exact h values only (deadline/budget returns are not cached), so it is reused.

    # 2. Sampled states
    rng_a = random.Random(stable_seed(cfg.seed, "astar", task["grid"], task["yor"], task["pid"],
                                      task["M"], task["tp"], tr))
    sampled = [("root", initial)]
    if path:
        sampled += [("path", s) for s in path[:-1]]
    first = expanded[:cfg.astar_first]
    rest = expanded[cfg.astar_first:]
    sampled += [("astar", s) for s in first]
    sampled += [("astar", s) for s in rng_a.sample(rest, min(cfg.astar_random, len(rest)))]
    # Walk seed is independent of M, so both M values see the same walk states.
    rng_w = random.Random(stable_seed(cfg.seed, "walk", task["grid"], task["yor"], task["pid"],
                                      task["tp"], tr))
    for _ in range(cfg.walks):
        s = initial
        for _ in range(cfg.walk_len):
            kids = [c for c in _orig_gpm(s) if not c.is_solved()]
            if not kids:
                break
            s = rng_w.choice(kids)
            sampled.append(("walk", s))

    # 3. Admissibility reference C*
    cstar_sources = {}
    ref = task.get("ref") if access == "exit" else None   # reference results were produced under the exit rule
    if ref is not None and M == 10000.0 and tr:
        cstar_sources["ref"] = ref["J"]
    if astar_info["C"] is not None:
        cstar_sources["astar"] = astar_info["C"]
    indep_info = None
    if cfg.indep_nodes > 0:
        indep_info = indep_search(initial, M, gw, cfg.indep_nodes, cfg.indep_time, cfg.indep_gen)
        if indep_info["C"] is not None:
            cstar_sources["indep"] = indep_info["C"]
    vals = list(cstar_sources.values())
    cstar_agree = (max(vals) - min(vals) < EPS) if vals else None
    if len(vals) >= 2:
        cnt.check("aux_cstar_agree", cstar_agree,
                  example=dict(base_ex, cstar_sources=cstar_sources))
    # Both searches exhausted (no solution, e.g. TR off) counts as agreement.
    if indep_info is not None and indep_info["status"] == "exhausted":
        cnt.check("aux_cstar_agree", astar_info["status"] == "exhausted",
                  example=dict(base_ex, astar=astar_info, indep=indep_info))

    h0 = sv._h(initial)
    for srcname, C in cstar_sources.items():
        cnt.check("P5_adm_root", h0 <= C + EPS,
                  example=dict(base_ex, cstar_source=srcname, Cstar=C, h_root=h0,
                               blocks=blocks_repr(initial)))
    # Certificate independent of h_d: if the h_0-A* did not finish, h(s0) <= LB <= C* still confirms admissibility
    # (otherwise inconclusive, not a violation).
    cert = None
    if indep_info is not None and indep_info["C"] is None and indep_info["status"] != "exhausted":
        cert = bool(h0 <= indep_info["LB"] + EPS)
    # On the optimal path: h(s_k) <= C* - g_k (own A* path, smallest C*).
    if path and vals:
        Cmin = min(vals)
        for s in path:
            hk = sv._h(s)
            gk = M * s.move_count + s.total_distance
            cnt.check("P5_adm_path", hk <= Cmin - gk + EPS,
                      example=dict(base_ex, Cstar=Cmin, g=gk, h=hk, blocks=blocks_repr(s)))

    # 4. Edge checks
    rng_c = random.Random(stable_seed(cfg.seed, "child", task["grid"], task["yor"], task["pid"],
                                      task["tp"], tr))
    seen_parent = set()
    exit_done = set()
    legacy_sv = SearchSolver(gw, gh, M=M, hd_impl="legacy", yard=yard) if cfg.legacy_states > 0 else None
    legacy_info = {"checked": 0, "mismatch": 0, "skipped": 0}
    truncated = False

    def exit_check(s, hs):
        """P6: state where the target can reach the exit in one move.
        Skipped when a polyomino target sits at a blocked exit origin (outside the P6 premise)."""
        k = s.get_hash()
        if k in exit_done:
            return
        exit_done.add(k)
        if at_blocked_exit(s):
            cnt.eq["info_p6_skipped_lane_start"] += 1
            return
        ti = s.get_target_index()
        ex = s.exit_items(ti, s._get_reachable_positions(ti))
        if not ex:
            return
        dmin = min(r[2] for r in ex)
        e = cnt.exit
        e["states"] += 1
        e["dmin_max"] = max(e["dmin_max"], dmin)
        if dmin > M + 1:
            e["dmin_gt_M1"] += 1
        exact = abs(hs - (M + dmin)) < EPS
        if exact:
            e["exact"] += 1
        exd = dict(base_ex, h=hs, d_min=dmin, blocks=blocks_repr(s))
        if dmin <= M + 1:
            cnt.check("P6_exact", exact, example=exd)
        elif not exact:
            e["inexact_allowed"] += 1
        cnt.check("P6_bounds", M + min(dmin, M + 1) - EPS <= hs <= M + dmin + EPS, example=exd)
        if s.access == "exit":
            cnt.check("P6_legal", ti in s.movable_block_indices(), example=exd)
        elif ti not in s.movable_block_indices():
            # last rule: the transporter may be in a disconnected region, so the target is not reachable.
            # The solver does not use the early exit then, so this is counted as information, not a violation.
            cnt.eq["info_p6_target_not_accessible_last"] += 1

    for src, s in sampled:
        if time.time() - t_start > cfg.task_time:
            truncated = True
            break
        k = s.get_hash()
        if k in seen_parent or s.is_solved():
            continue
        seen_parent.add(k)
        hs = sv._h(s)
        if hs >= SENT:
            cnt.states_inf += 1
            continue
        cnt.states[src] += 1
        exit_check(s, hs)

        # Auxiliary: dom = legacy values (first legacy_states parent states, per-call deadline)
        if legacy_sv is not None and legacy_info["checked"] + legacy_info["skipped"] < cfg.legacy_states:
            legacy_sv._deadline = time.time() + cfg.legacy_deadline
            try:
                hl = legacy_sv.heuristic(s)
                legacy_info["checked"] += 1
                if abs(hl - hs) > EPS:
                    legacy_info["mismatch"] += 1
                    cnt.check("aux_dom_eq_legacy", False,
                              example=dict(base_ex, h_dom=hs, h_legacy=hl, blocks=blocks_repr(s)))
                else:
                    cnt.check("aux_dom_eq_legacy", True)
            except HeuristicTimeout:
                legacy_info["skipped"] += 1
            finally:
                legacy_sv._deadline = None

        kids = _orig_gpm(s)
        by_type = {t: [] for t in EDGE_TYPES}
        for c in kids:
            by_type[edge_type(s, c)].append(c)
        caps = cfg.root_caps if src == "root" else cfg.caps
        chosen = []
        for t in EDGE_TYPES:
            cnt.children_total[t] += len(by_type[t])
            cap = caps["tgt"] if t == "tgt_goal" else caps[t]
            lst = by_type[t]
            chosen += lst if len(lst) <= cap else rng_c.sample(lst, cap)

        for c in chosen:
            t = edge_type(s, c)
            kappa = c.move_count - s.move_count
            d = c.total_distance - s.total_distance
            cost = M * kappa + d
            hc = sv._h(c)
            cnt.edges[src][t] += 1
            if hc >= SENT:
                cnt.children_inf += 1
                continue
            ex = None

            def mk():
                return dict(base_ex, source=src, parent_moves=s.move_count,
                            parent_dist=s.total_distance, blocks=blocks_repr(s),
                            action=action_repr(s, c), edge_type=t, h_s=hs, h_child=hc, c=cost)

            ok = hs <= cost + hc + EPS
            cnt.check("P1_consistency", ok, example=None if ok else mk())
            if t in ("reloc", "tr"):
                ok = hc >= hs - M - EPS
                cnt.check("P2_nontarget_M", ok, example=None if ok else mk(),
                          eq=abs(hc - (hs - M)) < EPS)
                if c.is_solved() and lane_target(s):
                    cnt.eq["info_nontarget_goal_lane"] += 1      # polyomino: lane cleared, solved (expected)
                else:
                    ok = not c.is_solved()
                    cnt.check("aux_nontarget_not_goal", ok, example=None if ok else mk())
            elif t == "tgt":
                if at_blocked_exit(c):
                    # Child target at a blocked exit origin: outside the P3a premise; use hc >= hs - d - M.
                    ok = hc >= hs - d - M - EPS
                    cnt.check("P3a_lane_target_dM", ok, example=None if ok else mk())
                else:
                    ok = hc >= hs - d - EPS
                    cnt.check("P3a_target_d", ok, example=None if ok else mk(),
                              eq=abs(hc - (hs - d)) < EPS)
                ok = hc >= max(0.0, hs - cost) - EPS
                cnt.check("P3b_target_code_c", ok, example=None if ok else mk())
            else:  # tgt_goal
                ok = hs <= M + d + EPS
                cnt.check("P3c_goal_ub", ok, example=None if ok else mk(),
                          eq=abs(hs - (M + d)) < EPS)
                ok = hc >= max(0.0, hs - cost) - EPS
                cnt.check("P3b_target_code_c", ok, example=None if ok else mk())
                ok = hc == 0.0
                cnt.check("P4_goal_h0", ok, example=None if ok else mk())
                raw = sv.heuristic(c)
                cnt.goal_raw[str(raw)] += 1
                # Why goal children are excluded from P3a: h(s) - d > 0 = h(s') (informational)
                if hs - d > hc + EPS:
                    cnt.eq["info_goal_excluded_needed"] += 1
            if t != "tgt_goal" and not c.is_solved():      # children solved by a non-target move (polyomino lane) are outside P6
                exit_check(c, hc)

    row.update(
        status="ok",
        truncated=truncated,
        states=cnt.states, states_inf=cnt.states_inf, children_inf=cnt.children_inf,
        edges=cnt.edges, children_total=cnt.children_total,
        checks=dict(cnt.checks), viol=dict(cnt.viol), eq=dict(cnt.eq),
        exit=cnt.exit, goal_raw=dict(cnt.goal_raw),
        h_root=h0, cstar_sources=cstar_sources, cstar_agree=cstar_agree,
        astar=astar_info, indep=indep_info, indep_cert=cert, legacy=legacy_info,
        h_evals=sv.stats.get("hd_calls"),
        examples=cnt.examples,
        elapsed_s=round(time.time() - t_start, 3),
    )
    return row


# Parallel execution
_CFG = None


def _init_worker(cfg):
    global _CFG
    _CFG = cfg
    lim = int(cfg.mem_gb * (1 << 30))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except (ValueError, OSError):
        pass


def _run(task):
    try:
        return run_task(task, _CFG)
    except MemoryError:
        return {**{k: task[k] for k in ("grid", "yor", "pid", "M", "tp", "tr", "file_sha")},
                "status": "mem_error"}
    except Exception as e:          # record and continue (errors are counted in the summary)
        import traceback
        return {**{k: task[k] for k in ("grid", "yor", "pid", "M", "tp", "tr", "file_sha")},
                "status": "error", "error": repr(e), "trace": traceback.format_exc()[-2000:]}


def task_key(r):
    return (r["grid"], r["yor"], int(r["pid"]), float(r["M"]), str(r["tp"]), bool(r["tr"]), r.get("access", "exit"))


def load_refs():
    """A* optimal costs of the development-set baseline runs (M = 10^4, TR on): (grid, yor, pid, tp) -> {J, moves,
        dist, file_sha}."""
    refs = {}
    for tp, p in REF_RESULTS.items():
        if not os.path.exists(p):
            continue
        with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as f:
            for line in f:
                r = json.loads(line)
                if r.get("algo") != "astar" or r.get("status") != "solved" or str(r.get("tp")) != tp:
                    continue
                if not r.get("tr", True) or float(r.get("M", 0)) != 10000.0:
                    continue
                J = 10000.0 * r["moves"] + r["dist"]
                if abs(J - float(r["J"])) > EPS:
                    raise ValueError(f"reference J mismatch: {r}")
                refs[(r["grid"], r["yor"], int(r["pid"]), tp)] = {
                    "J": J, "moves": r["moves"], "dist": r["dist"], "file_sha": r["file_sha"]}
    return refs


def build_tasks(cfg):
    refs = load_refs()
    tasks = []
    for grid, yor in DOMAINS:
        for tr, n in ((True, cfg.n_problems), (False, cfg.n_problems_troff)):
            for pid in range(1, n + 1):
                path = os.path.join(cfg.problems_root, grid, f"YOR{yor}", f"problem_{pid}",
                                    f"problem_{pid}.txt")
                sha = file_sha(path)
                for M in cfg.Ms:
                    for tp in cfg.tps:
                        ref = refs.get((grid, yor, pid, tp))
                        if ref is not None and ref["file_sha"] != sha:
                            raise ValueError(f"reference file_sha differs from the instance file: {path}")
                        t = {"grid": grid, "yor": yor, "pid": pid, "M": float(M), "tp": tp,
                             "tr": tr, "path": path, "file_sha": sha, "ref": ref}
                        if getattr(cfg, "access", "exit") != "exit":
                            t["access"] = cfg.access
                        tasks.append(t)
    # Heavy tasks (large grid, high YOR) first to shorten the tail
    order = {"20X10": 0, "15X10": 1, "10X10": 2}
    tasks.sort(key=lambda t: (order.get(t["grid"], 3), -float(t["yor"]), not t["tr"], t["pid"]))   # unknown grids last
    return tasks, refs


def git_info():
    def run(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    head = run("git", "rev-parse", "HEAD")
    dirty = run("git", "status", "--porcelain", "--", "psrp")
    return {"git_head": head, "git_dirty_core_or_script": bool(dirty), "git_dirty_detail": dirty}


# Summary
PROPS = ["P1_consistency", "P2_nontarget_M", "P3a_target_d", "P3b_target_code_c", "P3c_goal_ub",
         "P4_goal_h0", "P5_adm_root", "P5_adm_path", "P6_exact", "P6_bounds", "P6_legal",
         "aux_nontarget_not_goal", "aux_cstar_agree", "aux_dom_eq_legacy",
         "P3a_lane_target_dM"]       # general yards (polyomino lane) only


def cond_name(M, tp, tr):
    return f"M={int(M)} TP={'∞' if tp == 'inf' else tp} TR={'on' if tr else 'off'}"


def aggregate(rows):
    def empty():
        return {"tasks": 0, "infeasible": 0, "errors": 0, "truncated": 0,
                "edges": {t: 0 for t in EDGE_TYPES}, "edges_by_source": {s: 0 for s in SOURCES},
                "children_total": {t: 0 for t in EDGE_TYPES},
                "states": {s: 0 for s in SOURCES}, "states_inf": 0, "children_inf": 0,
                "checks": defaultdict(int), "viol": defaultdict(int), "eq": defaultdict(int),
                "exit": {"states": 0, "exact": 0, "dmin_max": 0, "dmin_gt_M1": 0, "inexact_allowed": 0},
                "goal_raw": defaultdict(int), "elapsed_s": 0.0, "h_evals": 0,
                "astar_solved": 0, "indep_solved": 0, "indep_exhausted": 0, "ref_known": 0,
                "indep_cert_verified": 0, "indep_cert_inconclusive": 0,
                "legacy": {"checked": 0, "mismatch": 0, "skipped": 0}}

    groups = defaultdict(empty)
    for r in rows:
        keys = [("cond", cond_name(r["M"], r["tp"], r["tr"])),
                ("cond_domain", cond_name(r["M"], r["tp"], r["tr"]) + f" | {r['grid']} YOR{r['yor']}"),
                ("M_tr_domain", f"M={int(r['M'])} TR={'on' if r['tr'] else 'off'} | {r['grid']} YOR{r['yor']}"),
                ("M_tr", f"M={int(r['M'])} TR={'on' if r['tr'] else 'off'}"),
                ("all", "all")]
        for k in keys:
            g = groups[k]
            g["tasks"] += 1
            if r["status"] == "infeasible":
                g["infeasible"] += 1
                continue
            if r["status"] != "ok":
                g["errors"] += 1
                continue
            g["truncated"] += int(bool(r.get("truncated")))
            for s in SOURCES:
                g["states"][s] += r["states"][s]
                for t in EDGE_TYPES:
                    g["edges"][t] += r["edges"][s][t]
                    g["edges_by_source"][s] += r["edges"][s][t]
            for t in EDGE_TYPES:
                g["children_total"][t] += r["children_total"][t]
            g["states_inf"] += r["states_inf"]
            g["children_inf"] += r["children_inf"]
            for d, src in ((g["checks"], r["checks"]), (g["viol"], r["viol"]), (g["eq"], r["eq"]),
                           (g["goal_raw"], r["goal_raw"])):
                for kk, v in src.items():
                    d[kk] += v
            for kk in ("states", "exact", "dmin_gt_M1", "inexact_allowed"):
                g["exit"][kk] += r["exit"][kk]
            g["exit"]["dmin_max"] = max(g["exit"]["dmin_max"], r["exit"]["dmin_max"])
            g["elapsed_s"] += r["elapsed_s"]
            g["h_evals"] += r.get("h_evals") or 0
            g["astar_solved"] += int(r["astar"]["C"] is not None)
            ind = r.get("indep") or {}
            g["indep_solved"] += int(ind.get("C") is not None)
            g["indep_exhausted"] += int(ind.get("status") == "exhausted")
            if r.get("indep_cert") is True:
                g["indep_cert_verified"] += 1
            elif r.get("indep_cert") is False:
                g["indep_cert_inconclusive"] += 1
            g["ref_known"] += int("ref" in r["cstar_sources"])
            for kk in ("checked", "mismatch", "skipped"):
                g["legacy"][kk] += r["legacy"][kk]
    out = {}
    for (kind, name), g in groups.items():
        g["checks"] = dict(g["checks"]); g["viol"] = dict(g["viol"]); g["eq"] = dict(g["eq"])
        g["goal_raw"] = dict(g["goal_raw"])
        g["edges_total"] = sum(g["edges"].values())
        g["elapsed_s"] = round(g["elapsed_s"], 1)
        out.setdefault(kind, {})[name] = g
    return out


def fmt(n):
    return f"{n:,}"


def write_summary(out_dir, rows, meta):
    agg = aggregate(rows)
    examples = [dict(ex, task=task_key(r)) for r in rows if r.get("status") == "ok"
                for ex in r.get("examples", [])]
    summary = {"meta": meta, "aggregate": agg, "violation_examples": examples[:50],
               "errors": [r for r in rows if r.get("status") not in ("ok", "infeasible")][:20]}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    A = agg.get("all", {}).get("all")
    L = []
    L.append("# Edge-inequality sample check: summary\n")
    L.append(f"- Generated: {meta.get('finished') or datetime.now().isoformat(timespec='seconds')}, "
             f"git `{(meta.get('git') or {}).get('git_head', '?')[:10]}`"
             f"{' (psrp/ dirty)' if (meta.get('git') or {}).get('git_dirty_core_or_script') else ''}, "
             f"h implementation `dom`, instances `instances/dev` (test set not used)")
    cfg = meta.get("config", {})
    L.append(f"- Sample: 9 domains x first {cfg.get('n_problems')} instances (TR on) / first {cfg.get('n_problems_troff')} (TR off) x "
             f"M in {{{', '.join(str(int(m)) for m in cfg.get('Ms', []))}}} x TP in {{{', '.join(cfg.get('tps', []))}}}, TI on, "
             f"seed {cfg.get('seed')}")
    L.append(f"- State sources: root, optimal path and expanded states of own A* (node_limit {cfg.get('astar_nodes')})"
             f"(first {cfg.get('astar_first')} + random {cfg.get('astar_random')}), random walks {cfg.get('walks')} x {cfg.get('walk_len')} steps. "
             f"Child sample cap per state: non-target moves {cfg.get('caps', {}).get('reloc')}, TR {cfg.get('caps', {}).get('tr')}, "
             f"target moves {cfg.get('caps', {}).get('tgt')} (root {cfg.get('root_caps', {}).get('reloc')}/"
             f"{cfg.get('root_caps', {}).get('tr')}/{cfg.get('root_caps', {}).get('tgt')})")
    if meta.get("wall_s") is not None:
        segs = meta.get("previous_segments", [])
        tot = meta["wall_s"] + sum(sg.get("wall_s") or sg.get("wall_s_approx") or 0 for sg in segs)
        if segs:
            L.append(f"- {len(segs) + 1} run segments (interrupted runs continued with `--resume`, code sha checked): "
                     + ", ".join(f"from {sg.get('started')}, {(sg.get('wall_s') or sg.get('wall_s_approx') or 0) / 60:.1f} min"
                                 f"{' (interrupted; end time = last write)' if sg.get('interrupted') else ''}" for sg in segs)
                     + f", from {meta.get('started')}, {meta['wall_s'] / 60:.1f} min")
        L.append(f"- Total wall clock {tot / 60:.1f} min, workers {cfg.get('workers')} (affinity {meta.get('affinity')}), "
                 f"task CPU total {A['elapsed_s'] / 3600:.2f} h" if A else "")
    for note in meta.get("notes", []):
        L.append(f"- {note}")
    if A:
        L.append(f"- **Edges checked: {fmt(A['edges_total'])}, violations: "
                 f"{sum(v for k, v in A['viol'].items() if k.startswith('P'))}** "
                 f"(tasks {fmt(A['tasks'])}, infeasible skipped {A['infeasible']}, errors {A['errors']}, time-truncated {A['truncated']})")
    L.append("")

    def viol_cell(g, p):
        c = g["checks"].get(p, 0)
        return f"{g['viol'].get(p, 0)} / {fmt(c)}" if c else "—"

    # Table 1: by condition
    L.append("## Table 1. Edges checked and violations by condition (violations / checks)\n")
    L.append("| Condition | Tasks | Edges | Non-target moves | TR | Target moves (reaching exit) | P1 consistency | P2 h' >= h - M | "
             "P3a h' >= h - d | P3b h' >= h - c | P3c h <= M + d | P4 h(goal)=0 |")
    L.append("|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|")
    conds = sorted(agg.get("cond", {}).items(),
                   key=lambda kv: (-float(kv[0].split()[0][2:]), "TR=off" in kv[0], kv[0]))
    for name, g in conds:
        e = g["edges"]
        L.append(f"| {name} | {g['tasks']} | {fmt(g['edges_total'])} | {fmt(e['reloc'])} | {fmt(e['tr'])} | "
                 f"{fmt(e['tgt'] + e['tgt_goal'])} ({fmt(e['tgt_goal'])}) | "
                 + " | ".join(viol_cell(g, p) for p in PROPS[:6]) + " |")
    if A:
        e = A["edges"]
        L.append(f"| **Total** | {A['tasks']} | **{fmt(A['edges_total'])}** | {fmt(e['reloc'])} | {fmt(e['tr'])} | "
                 f"{fmt(e['tgt'] + e['tgt_goal'])} ({fmt(e['tgt_goal'])}) | "
                 + " | ".join(viol_cell(A, p) for p in PROPS[:6]) + " |")
    L.append("")

    # Table 2: M = 10^4, TR on, all TPs, by domain
    L.append("## Table 2. M = 10,000, TR on, TP inf/600/400 pooled, by domain\n")
    L.append("| Domain | Edges | Non-target moves | TR | Target moves (reaching exit) | Consistency violations | h' >= h - M violations (equal) | "
             "h' >= h - d violations (equal) | h <= M + d violations | One-move-exit states: h = M + d_min |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    md = agg.get("M_tr_domain", {})
    tot = None
    for grid, yor in DOMAINS:
        g = md.get(f"M=10000 TR=on | {grid} YOR{yor}")
        if not g:
            continue
        e = g["edges"]
        L.append(f"| {grid.replace('X', '×')} YOR{yor} | {fmt(g['edges_total'])} | {fmt(e['reloc'])} | {fmt(e['tr'])} | "
                 f"{fmt(e['tgt'] + e['tgt_goal'])} ({fmt(e['tgt_goal'])}) | {g['viol'].get('P1_consistency', 0)} | "
                 f"{g['viol'].get('P2_nontarget_M', 0)} ({fmt(g['eq'].get('P2_nontarget_M', 0))}) | "
                 f"{g['viol'].get('P3a_target_d', 0)} ({fmt(g['eq'].get('P3a_target_d', 0))}) | "
                 f"{g['viol'].get('P3c_goal_ub', 0)} | {fmt(g['exit']['exact'])} / {fmt(g['exit']['states'])} |")
    g = agg.get("M_tr", {}).get("M=10000 TR=on")
    if g:
        e = g["edges"]
        L.append(f"| **Total** | **{fmt(g['edges_total'])}** | {fmt(e['reloc'])} | {fmt(e['tr'])} | "
                 f"{fmt(e['tgt'] + e['tgt_goal'])} ({fmt(e['tgt_goal'])}) | {g['viol'].get('P1_consistency', 0)} | "
                 f"{g['viol'].get('P2_nontarget_M', 0)} ({fmt(g['eq'].get('P2_nontarget_M', 0))}) | "
                 f"{g['viol'].get('P3a_target_d', 0)} ({fmt(g['eq'].get('P3a_target_d', 0))}) | "
                 f"{g['viol'].get('P3c_goal_ub', 0)} | {fmt(g['exit']['exact'])} / {fmt(g['exit']['states'])} |")
    L.append("")
    L.append("Equal = number of edges where the bound is attained exactly (the bound cannot be raised).\n")

    # Table 3: admissibility, early exit, auxiliary
    L.append("## Table 3. Admissibility, early exit, auxiliary checks (by condition, violations / checks)\n")
    L.append("| Condition | P5 h(s0) <= C* (task x C* source) | P5 path h(s_k) <= C* - g_k | C* source (reference / A* / h_0-A*) | C* agree | "
             "h(s0) <= LB(h_0-A*) verified / inconclusive | "
             "P6 h = M + d_min (d_min <= M+1) | P6 bounds | P6 target movable | One-move-exit states (max d_min, > M+1) | "
             "dom = legacy (skipped) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, g in conds:
        x = g["exit"]
        L.append(f"| {name} | {viol_cell(g, 'P5_adm_root')} | {viol_cell(g, 'P5_adm_path')} | "
                 f"{g['ref_known']} / {g['astar_solved']} / {g['indep_solved']} | {viol_cell(g, 'aux_cstar_agree')} | "
                 f"{g['indep_cert_verified']} / {g['indep_cert_inconclusive']} | "
                 f"{viol_cell(g, 'P6_exact')} | {viol_cell(g, 'P6_bounds')} | {viol_cell(g, 'P6_legal')} | "
                 f"{fmt(x['states'])} ({x['dmin_max']}, {x['dmin_gt_M1']}) | "
                 f"{g['legacy']['mismatch']} / {fmt(g['legacy']['checked'])} ({g['legacy']['skipped']}) |")
    L.append("")
    if A:
        L.append(f"- `_h` = 0 on all {fmt(A['checks'].get('P4_goal_h0', 0))} goal-state children. "
                 f"Raw `heuristic()` value distribution without the zero branch: {A['goal_raw']} (= M, so h(goal) = M > h* = 0 without it).")
        L.append(f"- Why goal-reaching children are excluded from P3a: among goal-reaching edges, "
                 f"{fmt(A['eq'].get('info_goal_excluded_needed', 0))} / {fmt(A['edges']['tgt_goal'])} have h(s) - d > 0 = h(s').")
        L.append(f"- Sampled states with h(s) = inf: {A['states_inf']}, children: {A['children_inf']} (0 expected: only feasible instances are used).")
        L.append(f"- Sampled parent states (by source): {A['states']}; edges (by source): {A['edges_by_source']}; "
                 f"total children before sampling: {A['children_total']}.")
    L.append("- C* sources: reference = A* solutions in the reference results files (M = 10^4, TR on); "
             "A* = this script's A* (when solved within node_limit); h_0-A* = A* with the trivial admissible heuristic "
             "h_0 = M + remaining columns to the exit (re-expansion allowed, small limits), the only check independent of h_d. "
             "If h_0-A* hit its limit, min OPEN f is a lower bound on C*: h(s0) <= LB confirms admissibility, "
             "otherwise the task is inconclusive (not a violation). "
             "C* agreement also counts TR-off tasks where both searches exhausted (no solution).")
    L.append("- M = 100 is for comparison. States with d_min > M + 1 = 101 only get the P6 bounds check; "
             "h < M + d_min there is not a violation.")
    L.append("")
    if examples:
        L.append("## Violation examples (up to 10)\n")
        for ex in examples[:10]:
            L.append("```json\n" + json.dumps(ex, ensure_ascii=False) + "\n```")
    else:
        L.append("Violation examples: none.")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="results/edge_check")
    ap.add_argument("--problems_root", default="instances/dev")
    ap.add_argument("--Ms", default="10000,100")
    ap.add_argument("--tps", default="inf,600,400")
    ap.add_argument("--access", default="exit", choices=["exit", "last"],
                    help="access rule; with last, reference results (exit rule) are not used")
    ap.add_argument("--n_problems", type=int, default=30, help="TR on: instances 1..n per domain")
    ap.add_argument("--n_problems_troff", type=int, default=10, help="TR off: instances 1..n per domain")
    ap.add_argument("--domains", default="all", help="all or comma list, e.g. 10X10/0.3,20X10/0.7")
    ap.add_argument("--seed", type=int, default=20261006)
    ap.add_argument("--astar_nodes", type=int, default=300)
    ap.add_argument("--astar_time", type=float, default=60.0)
    ap.add_argument("--astar_first", type=int, default=4)
    ap.add_argument("--astar_random", type=int, default=6)
    ap.add_argument("--walks", type=int, default=3)
    ap.add_argument("--walk_len", type=int, default=8)
    ap.add_argument("--cap_reloc", type=int, default=30)
    ap.add_argument("--cap_tr", type=int, default=15)
    ap.add_argument("--cap_tgt", type=int, default=15)
    ap.add_argument("--root_cap_reloc", type=int, default=100)
    ap.add_argument("--root_cap_tr", type=int, default=40)
    ap.add_argument("--root_cap_tgt", type=int, default=40)
    ap.add_argument("--indep_nodes", type=int, default=20000, help="expansion limit of h_0-A* (independent of h_d), 0 = off")
    ap.add_argument("--indep_time", type=float, default=10.0)
    ap.add_argument("--indep_gen", type=int, default=200000)
    ap.add_argument("--legacy_states", type=int, default=6)
    ap.add_argument("--legacy_deadline", type=float, default=2.0)
    ap.add_argument("--task_time", type=float, default=600.0, help="per-task safety limit (s); when exceeded, stop sampling and record truncated")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mem_gb", type=float, default=8.0)
    ap.add_argument("--limit_tasks", type=int, default=0, help="debug: first n tasks only")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summarize_only", action="store_true")
    cfg = ap.parse_args()

    root = os.path.normpath(cfg.problems_root)
    if "test" in root.split(os.sep):
        sys.exit("instances/test is not used here (development set only).")
    cfg.Ms = [float(m) for m in cfg.Ms.split(",")]
    cfg.tps = [t.strip() for t in cfg.tps.split(",")]
    cfg.caps = {"reloc": cfg.cap_reloc, "tr": cfg.cap_tr, "tgt": cfg.cap_tgt}
    cfg.root_caps = {"reloc": cfg.root_cap_reloc, "tr": cfg.root_cap_tr, "tgt": cfg.root_cap_tgt}
    global DOMAINS
    if cfg.domains != "all":
        DOMAINS = [tuple(d.split("/")) for d in cfg.domains.split(",")]
    os.makedirs(cfg.out_dir, exist_ok=True)
    res_path = os.path.join(cfg.out_dir, "results.jsonl")
    meta_path = os.path.join(cfg.out_dir, "meta.json")
    cfg_dict = {k: v for k, v in vars(cfg).items()}

    if cfg.summarize_only:
        rows = [json.loads(l) for l in open(res_path)]
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"config": cfg_dict}
        write_summary(cfg.out_dir, rows, meta)
        print(open(os.path.join(cfg.out_dir, "summary.md")).read())
        return

    tasks, refs = build_tasks(cfg)
    if cfg.limit_tasks:
        tasks = tasks[:cfg.limit_tasks]
    done = set()
    if cfg.resume and os.path.exists(res_path):
        for l in open(res_path):
            r = json.loads(l)
            if r.get("status") in ("ok", "infeasible"):
                done.add(task_key(r))
    todo = [t for t in tasks if task_key(t) not in done]
    if not cfg.resume and os.path.exists(res_path):
        os.remove(res_path)

    prev = None
    if cfg.resume and os.path.exists(meta_path):
        prev = json.load(open(meta_path))
    meta = {
        "experiment": "edge-inequality sample check",
        "started": datetime.now().isoformat(timespec="seconds"),
        "git": git_info(),
        "sha_core_solver": file_sha("psrp/solver.py"),
        "sha_core_game_state": file_sha("psrp/game_state.py"),
        "sha_script": file_sha("psrp/edge_check.py"),
        "python": sys.version.split()[0], "host": socket.gethostname(), "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "hd_impl": "dom", "ti_enabled": True,
        "ref_results": REF_RESULTS, "n_ref_optima": len(refs),
        "n_tasks": len(tasks), "n_todo": len(todo),
        "config": cfg_dict,
    }
    if prev is not None:
        # Resume: keep earlier segment records; continue the same results file only if the code is unchanged.
        for k in ("sha_core_solver", "sha_core_game_state"):
            if prev.get(k) != meta[k]:
                sys.exit(f"resume refused: {k} differs from the previous segment ({prev.get(k)} -> {meta[k]}); rerun with a new --out_dir")
        if prev.get("sha_script") != meta["sha_script"]:
            # Script changes are only recorded.
            meta["sha_script_previous"] = prev.get("sha_script")
        seg = {k: prev.get(k) for k in ("started", "finished", "wall_s", "git", "n_todo", "affinity")}
        if seg["finished"] is None and os.path.exists(res_path):
            # Interrupted segment: approximate the end time by the last write of the results file.
            last = datetime.fromtimestamp(os.path.getmtime(res_path))
            seg["finished_approx_last_write"] = last.isoformat(timespec="seconds")
            seg["wall_s_approx"] = round((last - datetime.fromisoformat(prev["started"])).total_seconds(), 1)
            seg["interrupted"] = True
        seg["n_rows_at_resume"] = len(done)
        meta["previous_segments"] = prev.get("previous_segments", []) + [seg]
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f"[edge_check] tasks {len(tasks)} (remaining {len(todo)}), workers {cfg.workers}, affinity {meta['affinity']}", flush=True)

    import multiprocessing as mp
    t0 = time.time()
    n_done = 0
    edges = 0
    viol = 0
    ctx = mp.get_context("fork")
    with ctx.Pool(cfg.workers, initializer=_init_worker, initargs=(cfg,), maxtasksperchild=50) as pool, \
            open(res_path, "a") as fout:
        for r in pool.imap_unordered(_run, todo, chunksize=1):
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1
            if r.get("status") == "ok":
                edges += sum(sum(v.values()) for v in r["edges"].values())
                viol += sum(v for k, v in r["viol"].items() if k.startswith("P"))
            elif r.get("status") != "infeasible":
                print(f"[edge_check] {r.get('status')}: {task_key(r)} {r.get('error', '')}", flush=True)
            if n_done % 50 == 0 or n_done == len(todo):
                print(f"[edge_check] {n_done}/{len(todo)} tasks, edges {edges:,}, violations {viol}, "
                      f"{time.time() - t0:.0f} s", flush=True)

    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["wall_s"] = round(time.time() - t0, 1)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    rows = [json.loads(l) for l in open(res_path)]
    write_summary(cfg.out_dir, rows, meta)
    print(open(os.path.join(cfg.out_dir, "summary.md")).read())


if __name__ == "__main__":
    main()

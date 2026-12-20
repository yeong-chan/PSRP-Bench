"""Tests that SearchSolver(hd_impl="dom") (dominance pruning + inner A*) matches "legacy" (plain Dijkstra).

    python -m tests.test_hd_dominance

Only the development set is read. Memory is capped at 8 GB (RLIMIT_AS); timings are indicative only.
  T1 same h_d values on root, random-walk (incl. TR) and A*-visited states over TP, TR, TI and M settings, and on
     small random instances; both _last_pushed sets must be sets of an optimal relaxed path.
  T2 same search: states, paths, moves, distance, expansions, h_d calls, generated, requeued and bounds agree for
     A*, WA*(1.5) and GBFS (plus eager evaluation, plain lazy bound, TP 400, TR off, TI off, M = 100 subsets).
  T3 bounds: partial_lb at the deadline and hd_pop_budget returns are <= true h_d; lb_raw <= C* on timeouts.
  T4 speed: dom root h_d is much faster than legacy on heavy 20x10 YOR0.7 roots (loose 10x criterion).
"""
import glob
import os
import random
import resource
import sys
import time
import traceback
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import psrp.solver as solver_mod                               # noqa: E402
from psrp.block import Block                                   # noqa: E402
from psrp.game_state import GameState                          # noqa: E402
from psrp.problem_loader import load_problem                   # noqa: E402
from psrp.solver import SearchSolver, HeuristicTimeout       # noqa: E402

INF = float("inf")
GRIDS = ("10X10", "15X10", "20X10")
YORS = ("0.3", "0.5", "0.7")
TPS = (INF, 600.0, 400.0)
MS = (100.0, 10000.0)
COMBOS = [(tp, tr, ti) for tp in TPS for tr in (True, False) for ti in (True, False)]   # 12 conditions
LEGACY_CAP = 10.0          # per-call cap (s) for legacy h_d; states above it are skipped and counted
TIMEOUT_STATUSES = ("time_limit", "hd_timeout", "root_hd_timeout")


def _path(set_name, grid, yor, pid):
    assert set_name == "dev", "the test set is locked and must not be read"
    base = os.path.join("instances", "dev")
    return os.path.join(ROOT, base, grid, f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")


def _n_problems(set_name, grid, yor):
    d = os.path.dirname(os.path.dirname(_path(set_name, grid, yor, 1)))
    return len(glob.glob(os.path.join(d, "problem_*")))


# common helpers
def _hd_pair(state, W, H, M):
    """(legacy value, dom value, legacy P, dom P, legacy s, dom s); legacy value is None if it exceeds LEGACY_CAP."""
    L = SearchSolver(W, H, M=M, hd_impl="legacy")
    D = SearchSolver(W, H, M=M, hd_impl="dom")
    L._deadline = time.time() + LEGACY_CAP
    t0 = time.perf_counter()
    try:
        vl = L.heuristic(state)
    except HeuristicTimeout:
        vl = None
    t1 = time.perf_counter()
    vd = D.heuristic(state)
    t2 = time.perf_counter()
    return vl, vd, L._last_pushed, D._last_pushed, t1 - t0, t2 - t1


def _true_hd(state, W, H, M):
    return SearchSolver(W, H, M=M, hd_impl="dom").heuristic(state)


def _pushed_ok(state, W, H, M, value, P):
    """Is P exactly the overlapped-block set of some optimal relaxed path?
    True iff the BFS shortest distance d_b over origins avoiding walls and blocks outside P equals
    d = value - M - M*|P| (a shorter path would overlap K subset of P with cost below h_d - M)."""
    t = state.get_target_block()
    if t is None or P is None:
        return False
    limit = state.transporter if isinstance(state.transporter, (int, float)) else INF
    wall, owner = set(), {}
    for i, b in enumerate(state.blocks):
        if b.is_target:
            continue
        for c in b.cells():
            if b.weight > limit:
                wall.add(c)
            else:
                owner[c] = i
    d = value - M - M * bin(P).count("1")
    if d < 0:
        return False
    mx, my = W - t.w, H - t.h

    def free(ox, oy):
        for r in range(t.h):
            for c in range(t.w):
                p = (ox + c, oy + r)
                if p in wall:
                    return False
                i = owner.get(p)
                if i is not None and not (P >> i) & 1:
                    return False
        return True

    dist = {(t.x, t.y): 0}
    q = deque([(t.x, t.y)])
    while q:
        ox, oy = q.popleft()
        if ox == mx:
            return dist[(ox, oy)] == d
        for nx, ny in ((ox - 1, oy), (ox + 1, oy), (ox, oy - 1), (ox, oy + 1)):
            if 0 <= nx <= mx and 0 <= ny <= my and (nx, ny) not in dist and free(nx, ny):
                dist[(nx, ny)] = dist[(ox, oy)] + 1
                q.append((nx, ny))
    return False


def _walk(state, rng, steps, p_tr=0.3):
    """Random walk; picks a TR move with probability p_tr when available (to produce states with removed blocks)."""
    out, cur = [], state
    for _ in range(steps):
        ch = cur.get_possible_moves()
        if not ch:
            break
        trs = [c for c in ch if c.move_type == "TR"]
        cur = rng.choice(trs) if (trs and rng.random() < p_tr) else rng.choice(ch)
        out.append(cur)
        if cur.is_solved():
            break
    return out


class _Rec(SearchSolver):
    """Records the states for which A* calls heuristic() (values come from the default implementation)."""
    def heuristic(self, state):
        self.rec.append(state)
        return super().heuristic(state)


def _astar_states(blocks, W, H, tp, tr, ti, rng, k, node_limit=150):
    s = _Rec(W, H, M=10000.0, lazy_proxy="tight")
    s.rec = []
    s.solve(blocks, algo="astar", transporter=tp, temp_retrieve=tr, ti_enabled=ti,
            node_limit=node_limit, time_limit=20)
    return rng.sample(s.rec, min(k, len(s.rec)))


def _random_instance(rng):
    """Small random instance (mixed weights, so some blocks are walls at TP 400)."""
    sizes = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)]
    while True:
        W, H = rng.choice([(4, 3), (5, 4), (6, 4), (6, 5), (8, 5), (7, 6), (10, 4)])
        tw, th = rng.choice(sizes)
        if tw >= W or th > H:
            continue
        tx, ty = rng.randint(0, W - tw - 1), rng.randint(0, H - th)
        occ = {(tx + c, ty + r) for r in range(th) for c in range(tw)}
        blocks = [Block(tx, ty, tw, th, is_target=True, weight=1.0)]
        for _ in range(rng.randint(1, (W * H) // 2)):
            bw, bh = rng.choice(sizes)
            if bw > W or bh > H:
                continue
            bx, by = rng.randint(0, W - bw), rng.randint(0, H - bh)
            cells = {(bx + c, by + r) for r in range(bh) for c in range(bw)}
            if cells & occ:
                continue
            occ |= cells
            blocks.append(Block(bx, by, bw, bh, weight=float(rng.choice([100, 300, 500, 700]))))
        if len(blocks) >= 2:
            return W, H, blocks


# T1: value equivalence
def test_value_equivalence():
    rng = random.Random(20261005)
    stat = {"cmp": 0, "bad": [], "skip_cap": 0, "lp_cmp": 0, "lp_same": 0, "lp_bad": [],
            "tr_states": 0, "t_leg": 0.0, "t_dom": 0.0, "by_src": {}}

    def check(state, W, H, src, n_root_blocks=None):
        if n_root_blocks is not None and len(state.blocks) < n_root_blocks:
            stat["tr_states"] += 1
        for M in MS:
            vl, vd, pl, pd, tl, td = _hd_pair(state, W, H, M)
            if vl is None:
                stat["skip_cap"] += 1
                continue
            stat["cmp"] += 1
            stat["by_src"][src] = stat["by_src"].get(src, 0) + 1
            stat["t_leg"] += tl
            stat["t_dom"] += td
            if vl != vd:
                stat["bad"].append((src, M, vl, vd, [(b.x, b.y, b.w, b.h, b.is_target, b.weight) for b in state.blocks]))
                continue
            if vd < 999999:
                stat["lp_cmp"] += 1
                stat["lp_same"] += int(pl == pd)
                for impl, P in (("legacy", pl), ("dom", pd)):
                    if not _pushed_ok(state, W, H, M, vd, P):
                        stat["lp_bad"].append((src, M, impl, vd, P))

    # (a) problem set: 2 dev problems per domain, cycling through the 12 conditions (TP x TR x TI)
    ci = 0
    for set_name in ("dev",):
        for grid in GRIDS:
            for yor in YORS:
                n = _n_problems(set_name, grid, yor)
                assert n > 0, f"{set_name} {grid} YOR{yor}: no problems"
                for pid in sorted(rng.sample(range(1, n + 1), 2)):
                    tp, tr, ti = COMBOS[ci % len(COMBOS)]
                    ci += 1
                    W, H, blocks = load_problem(_path(set_name, grid, yor, pid))
                    root = GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=ti)
                    src = f"{set_name}"
                    check(root, W, H, src + ":root")
                    for s in _walk(root, rng, 8):
                        check(s, W, H, src + ":walk", len(blocks))
                    for s in _astar_states(blocks, W, H, tp, tr, ti, rng, 8):
                        check(s, W, H, src + ":astar", len(blocks))
    # (b) small random instances (TP inf / 400 / False; False makes every non-target block a wall)
    for k in range(300):
        W, H, blocks = _random_instance(rng)
        tp = (INF, 400.0, False)[k % 3]
        tr, ti = rng.random() < 0.6, rng.random() < 0.7
        root = GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=ti)
        check(root, W, H, "rand:root")
        for s in _walk(root, rng, 6):
            check(s, W, H, "rand:walk", len(blocks))

    print(f"  compared {stat['cmp']} pairs (by source {stat['by_src']}), mismatches {len(stat['bad'])}, "
          f"skipped above legacy cap ({LEGACY_CAP:.0f} s) {stat['skip_cap']}, states with fewer blocks after TR {stat['tr_states']}")
    print(f"  h_d total time: legacy {stat['t_leg']:.2f} s, dom {stat['t_dom']:.2f} s")
    print(f"  _last_pushed: optimal-path set check, {2 * stat['lp_cmp']} cases, violations {len(stat['lp_bad'])}, "
          f"same set in both implementations {stat['lp_same']}/{stat['lp_cmp']} ({100.0 * stat['lp_same'] / max(1, stat['lp_cmp']):.1f}%)")
    assert not stat["bad"], f"h_d mismatch {len(stat['bad'])}: {stat['bad'][:3]}"
    assert not stat["lp_bad"], f"_last_pushed is not an optimal-path set: {stat['lp_bad'][:3]}"
    assert stat["cmp"] >= 3000, stat["cmp"]
    assert stat["tr_states"] >= 20, stat["tr_states"]
    assert stat["skip_cap"] <= 0.02 * (stat["cmp"] + stat["skip_cap"]), stat["skip_cap"]


# T2: search equivalence
def _run(impl, blocks, W, H, cfg):
    s = SearchSolver(W, H, M=cfg.get("M", 10000.0), lazy_proxy=cfg.get("proxy", "tight"), hd_impl=impl)
    t0 = time.perf_counter()
    path = s.solve(blocks, algo=cfg["algo"], transporter=cfg.get("tp", INF), temp_retrieve=cfg.get("tr", True),
                   ti_enabled=cfg.get("ti", True), node_limit=cfg["nl"], time_limit=cfg.get("tl", 120.0),
                   lazy=cfg.get("lazy", True))
    el = time.perf_counter() - t0
    st = s.stats
    f = path[-1] if path else None
    out = {"status": st["status"], "moves": f.move_count if f else None, "dist": f.total_distance if f else None,
           "nodes": st["nodes"], "hd_calls": st["hd_calls"], "generated": st["generated"],
           "requeued": st["requeued"], "lb_raw": st["lb_raw"], "path": [x.get_hash() for x in path]}
    return out, el


def test_search_equivalence():
    rng = random.Random(7)
    cases = []
    # Per domain, 2 dev problems x (A*, WA*(1.5), GBFS); the expansion cap (node_limit) is the deterministic stop.
    # Light domains use 2 random problems; heavy ones (15x10 0.7, 20x10 0.5 and 0.7) use 2 fixed problems that
    # legacy solves within seconds, with 12 expansions, to bound test time.
    nl = {("10X10", "0.3"): 400, ("10X10", "0.5"): 400, ("10X10", "0.7"): 200,
          ("15X10", "0.3"): 400, ("15X10", "0.5"): 60, ("20X10", "0.3"): 300}
    heavy = {("15X10", "0.7"): (1, 10), ("20X10", "0.5"): (6, 7), ("20X10", "0.7"): (22, 30)}
    for grid in GRIDS:
        for yor in YORS:
            if (grid, yor) in heavy:
                pids, lim = heavy[(grid, yor)], 12
            else:
                pids, lim = sorted(rng.sample(range(1, _n_problems("dev", grid, yor) + 1), 2)), nl[(grid, yor)]
            for pid in pids:
                for algo in ("astar", "wa_1.5", "gbfs"):
                    cases.append(((grid, yor, pid), {"algo": algo, "nl": lim}))
    # other conditions
    for (grid, yor, pid, lim) in (("10X10", "0.5", 3, 150), ("10X10", "0.7", 5, 150), ("15X10", "0.7", 4, 30)):
        for cfg in ({"algo": "astar", "lazy": False, "nl": min(lim, 40)},   # eager evaluation
                    {"algo": "astar", "proxy": "lb", "nl": lim},             # plain lazy bound
                    {"algo": "astar", "tp": 400.0, "nl": lim},
                    {"algo": "astar", "tr": False, "nl": lim},
                    {"algo": "wa_1.5", "ti": False, "nl": lim},
                    {"algo": "astar", "M": 100.0, "nl": lim}):
            cases.append(((grid, yor, pid), cfg))

    n_eq = n_skip = 0
    t_leg = t_dom = 0.0
    by_status = {}
    bad = []
    for (grid, yor, pid), cfg in cases:
        W, H, blocks = load_problem(_path("dev", grid, yor, pid))
        a, ta = _run("legacy", blocks, W, H, cfg)
        b, tb = _run("dom", blocks, W, H, cfg)
        t_leg += ta
        t_dom += tb
        if a["status"] in TIMEOUT_STATUSES or b["status"] in TIMEOUT_STATUSES:
            n_skip += 1          # a time-limit stop depends on wall-clock, so the pair is excluded
            continue
        if a != b:
            bad.append(((grid, yor, pid), cfg, {k: (a[k], b[k]) for k in a if a[k] != b[k] and k != "path"},
                        a["path"] == b["path"]))
        else:
            n_eq += 1
            by_status[a["status"]] = by_status.get(a["status"], 0) + 1
    print(f"  of {len(cases)} run pairs: equal {n_eq} (by status {by_status}), different {len(bad)}, excluded by time limit {n_skip}")
    print(f"  total time: legacy {t_leg:.1f} s, dom {t_dom:.1f} s")
    assert not bad, f"search results differ: {bad[:3]}"
    assert n_skip <= 2 and n_eq >= len(cases) - 2, (n_eq, n_skip)


# T3: lower bounds
class _StubClock:
    """Stub for time.time(): returns 0 for the first n_ok calls, then a huge value (deadline = 1.0)."""
    def __init__(self, n_ok):
        self.n, self.n_ok = 0, n_ok
        self.perf_counter = time.perf_counter

    def time(self):
        self.n += 1
        return 0.0 if self.n <= self.n_ok else 1e18


def _deadline_lb(impl, state, W, H, M, n_ok):
    """partial_lb of a heuristic() call cut off by the deadline (None if no exception)."""
    s = SearchSolver(W, H, M=M, hd_impl=impl)
    s._deadline = 1.0
    real = solver_mod.time
    solver_mod.time = _StubClock(n_ok)
    try:
        s.heuristic(state)
        return None
    except HeuristicTimeout as e:
        return e.partial_lb
    finally:
        solver_mod.time = real


def test_partial_lb_valid():
    rng = random.Random(11)
    states = []
    for grid in GRIDS:
        for yor in YORS:
            for pid in sorted(rng.sample(range(1, _n_problems("dev", grid, yor) + 1), 3)):
                W, H, blocks = load_problem(_path("dev", grid, yor, pid))
                root = GameState(blocks, W, H, transporter=INF, temp_retrieve=True)
                states += [(root, W, H)] + [(s, W, H) for s in _walk(root, rng, 4)]
    # heavy roots (dom also exceeds 256 pops, to exercise the 256-pop deadline check)
    for pid in (40, 94, 3, 24, 36, 100):
        W, H, blocks = load_problem(_path("dev", "20X10", "0.7", pid))
        states.append((GameState(blocks, W, H, transporter=INF, temp_retrieve=True), W, H))

    n = {"entry": 0, "mid_dom": 0, "mid_leg": 0, "budget": 0, "budget_hits": 0}
    gap = {"entry": [], "mid_dom": [], "mid_leg": []}
    for state, W, H in states:
        if state.is_solved():
            continue
        for M in MS:
            h = _true_hd(state, W, H, M)
            if h >= 999999:
                continue
            # (a) dom: deadline already passed at call start -> column-cut bound of the start label + M
            lb = _deadline_lb("dom", state, W, H, M, n_ok=0)
            assert lb is not None and M <= lb <= h, (lb, h)
            n["entry"] += 1
            gap["entry"].append(lb / h)
            # (b) passes the start check, hits the deadline at the 256th pop -> frontier min f + M (dom) / min cost + M (legacy)
            lb = _deadline_lb("dom", state, W, H, M, n_ok=1)
            if lb is not None:
                assert lb <= h, (lb, h)
                n["mid_dom"] += 1
                gap["mid_dom"].append(lb / h)
            if M == 10000.0:          # legacy is slow on heavy roots, so cut it at the first check (pop 256)
                lb = _deadline_lb("legacy", state, W, H, M, n_ok=0)
                if lb is not None:
                    assert lb <= h, (lb, h)
                    n["mid_leg"] += 1
                    gap["mid_leg"].append(lb / h)
            # (c) pop budget: return value <= h, and = h if the budget is not hit
            for impl in ("dom", "legacy"):
                for K in (1, 3, 10, 30, 100):
                    s = SearchSolver(W, H, M=M, hd_impl=impl, hd_pop_budget=K)
                    s._deadline = time.time() + LEGACY_CAP
                    try:
                        v = s.heuristic(state)
                    except HeuristicTimeout:
                        continue
                    hit = s.stats["hd_budget_hits"]
                    assert v <= h and (hit or v == h), (impl, K, v, h, hit)
                    n["budget"] += 1
                    n["budget_hits"] += hit
    assert n["entry"] >= 50 and n["mid_dom"] >= 1 and n["mid_leg"] >= 5 and n["budget_hits"] >= 50, n

    # (d) solve(): when stopped by the time limit, lb_raw <= C* (C* from the dom optimum)
    n_solve = 0
    for grid, yor, pid, tl in (("10X10", "0.5", 1, 1e-9), ("10X10", "0.7", 9, 1e-9), ("20X10", "0.5", 6, 1e-9),
                               ("20X10", "0.5", 6, 0.3), ("10X10", "0.7", 9, 0.3)):
        W, H, blocks = load_problem(_path("dev", grid, yor, pid))
        ref = SearchSolver(W, H, M=10000.0, lazy_proxy="tight")
        p = ref.solve(blocks, algo="astar", transporter=INF, temp_retrieve=True, node_limit=10 ** 7, time_limit=120)
        if not p:
            continue
        cstar = p[-1].move_count * 10000.0 + p[-1].total_distance
        for impl in ("dom", "legacy"):
            s = SearchSolver(W, H, M=10000.0, lazy_proxy="tight", hd_impl=impl)
            q = s.solve(blocks, algo="astar", transporter=INF, temp_retrieve=True, node_limit=10 ** 7, time_limit=tl)
            if q:
                continue          # solved within the limit (fast dom); not a bound check
            assert s.stats["status"] in TIMEOUT_STATUSES, s.stats["status"]
            assert s.stats["lb_raw"] is not None and s.stats["lb_raw"] <= cstar, (impl, s.stats["lb_raw"], cstar)
            n_solve += 1
    assert n_solve >= 4, n_solve

    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else None
    print(f"  deadline bound checks: dom start {n['entry']}, dom pop256 {n['mid_dom']}, legacy pop256 {n['mid_leg']}, no violations. "
          f"median partial_lb / h_d: dom start {med(gap['entry']):.3f}, dom pop256 "
          f"{med(gap['mid_dom']) if gap['mid_dom'] else float('nan'):.3f}, legacy pop256 {med(gap['mid_leg']):.3f}")
    print(f"  pop budget checks {n['budget']} (budget returns {n['budget_hits']}), no violations; solve() lb_raw <= C*: {n_solve} cases")


# T4: speed
def test_speed_root():
    pids = (3, 24, 51, 37, 20, 60, 90, 61, 35, 8)     # dev 20x10 YOR0.7 problems with heavy legacy root h_d
    t_leg = t_dom = 0.0
    rows = []
    for pid in pids:
        W, H, blocks = load_problem(_path("dev", "20X10", "0.7", pid))
        st = GameState(blocks, W, H, transporter=INF, temp_retrieve=True)
        L = SearchSolver(W, H, M=10000.0, hd_impl="legacy")
        D = SearchSolver(W, H, M=10000.0, hd_impl="dom")
        t0 = time.perf_counter()
        vl = L.heuristic(st)
        t1 = time.perf_counter()
        vd = D.heuristic(st)
        t2 = time.perf_counter()
        assert vl == vd, (pid, vl, vd)
        t_leg += t1 - t0
        t_dom += t2 - t1
        rows.append(f"#{pid} {t1 - t0:.2f}/{1000 * (t2 - t1):.1f}ms")
    print(f"  dev 20x10 YOR0.7, {len(pids)} roots: legacy {t_leg:.2f} s, dom {t_dom * 1000:.1f} ms "
          f"({t_leg / max(t_dom, 1e-9):.0f}x). per problem legacy s / dom ms: {', '.join(rows)}")
    print(f"  (load {os.getloadavg()[0]:.1f})")
    assert t_dom * 10 < t_leg, (t_leg, t_dom)


def run_all_tests():
    try:   # memory cap 8 GB
        resource.setrlimit(resource.RLIMIT_AS, (8 * 2 ** 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
    except (ValueError, OSError):
        pass
    tests = [("T1 h_d value equivalence (dom = legacy)", test_value_equivalence),
             ("T2 search equivalence (A*, WA*(1.5), GBFS)", test_search_equivalence),
             ("T3 bounds: partial_lb, pop budget, lb_raw", test_partial_lb_valid),
             ("T4 root h_d speed (dev 20x10 YOR0.7)", test_speed_root)]
    passed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"[PASS] {name} ({time.time() - t0:.0f} s)")
            passed += 1
        except Exception:
            print(f"[FAIL] {name} ({time.time() - t0:.0f} s)")
            traceback.print_exc()
    print(f"Results: {passed} passed, {len(tests) - passed} failed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

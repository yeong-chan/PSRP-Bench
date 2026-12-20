"""Tests for MBP-R (psrp.mbpr). Run: python -m tests.test_mbpr

T1 route fidelity   unit-cell random instances: chosen route (obstacle count, length) equals the h_d relaxation optimum;
                    multi-cell: memoryless route cost >= h_d - M.
T2 plan legality    consecutive states are children of the parent, the last state solves, g_val and J recompute.
T3 hand-made cases  success / TR needed / stuck_no_space / stuck_no_move / no_route / tie-breaking by exit proximity.
T4 soundness        small random instances: MBP-R moves >= A* optimal moves and J >= J*.
T5 regression       the 900 development instances (TP infinity, TR on) match the stored reference results
                    (status, moves, distance, path and extra fields).
"""
import hashlib
import json
import os
import random
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp.block import Block                       # noqa: E402
from psrp.game_state import GameState              # noqa: E402
from psrp.problem_loader import load_problem       # noqa: E402
from psrp.mbpr import MBPRSolver            # noqa: E402
from psrp.solver import SearchSolver             # noqa: E402

M = 10000
INF = float("inf")
GRIDS = ["10X10", "15X10", "20X10"]
YORS = ["0.3", "0.5", "0.7"]
REF = os.path.join(ROOT, "tests", "fixtures", "mbpr_dev_reference.jsonl")


def _dev_path(grid, yor, pid):
    return os.path.join(ROOT, "instances", "dev", grid, f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")


def _cells(x, y, w, h):
    return {(x + c, y + r) for r in range(h) for c in range(w)}


def _random_instance(rng, unit=False):
    """Small random instance (W, H, blocks); unit=True makes every block 1x1."""
    if unit:
        W, H = rng.randint(5, 10), rng.randint(3, 8)
        tw = th = 1
    else:
        W, H = rng.randint(5, 7), rng.randint(3, 5)
        tw, th = rng.choice([(1, 1), (2, 1), (1, 2), (2, 2)])
    tx, ty = rng.randint(0, W - tw - 1), rng.randint(0, H - th)
    blocks = [Block(tx, ty, tw, th, is_target=True, weight=1.0)]
    occ = _cells(tx, ty, tw, th)
    if unit:
        p = rng.choice([0.3, 0.5, 0.7])
        for x in range(W):
            for y in range(H):
                if (x, y) not in occ and rng.random() < p:
                    blocks.append(Block(x, y, 1, 1, weight=float(rng.randint(100, 900))))
    else:
        for _ in range(rng.randint(2, 9)):
            w, h = rng.choice([(1, 1), (1, 2), (2, 1), (2, 2)])
            x, y = rng.randint(0, W - w), rng.randint(0, H - h)
            c = _cells(x, y, w, h)
            if c & occ:
                continue
            occ |= c
            blocks.append(Block(x, y, w, h, weight=float(rng.randint(100, 900))))
    return W, H, blocks


def _state(W, H, blocks, tp, tr=True):
    return GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=True)


def _route_cost(state, path):
    """Recompute the memoryless route cost sum(1 + M * newly overlapped movable blocks) independently; also check the path."""
    t = state.get_target_block()
    lim = state.transporter if isinstance(state.transporter, (int, float)) else INF
    owner, wall = {}, set()
    for i, b in enumerate(state.blocks):
        if b.is_target:
            continue
        for p in _cells(b.x, b.y, b.w, b.h):
            if b.weight > lim:
                wall.add(p)
            else:
                owner[p] = i
    assert path[0] == (t.x, t.y), "path starts at the current target origin"
    assert path[-1][0] == state.w - t.w, "path ends at an exit-column origin"
    cost, k = 0, 0
    prev = set()
    for (a, b) in zip(path, path[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1, f"non-adjacent step {a}->{b}"
        assert 0 <= b[0] <= state.w - t.w and 0 <= b[1] <= state.h - t.h
        fp = _cells(b[0], b[1], t.w, t.h)
        assert not (fp & wall), "path overlaps an unmovable block"
        cur = {owner[p] for p in fp if p in owner}
        new = len(cur - prev)
        k += new
        cost += 1 + M * new
        prev = cur
    return cost, k, len(path) - 1


def _check_plan(blocks, W, H, tp, tr, path, solver):
    """Plan legality; path is a non-empty solve() result."""
    assert path[0].move_count == 0 and path[0].total_distance == 0 and path[0].g_val == 0
    assert {(b.x, b.y, b.w, b.h, b.weight, b.is_target) for b in path[0].blocks} == \
        {(b.x, b.y, b.w, b.h, b.weight, b.is_target) for b in blocks}, "first state = initial layout"
    J = 0.0
    for a, b in zip(path, path[1:]):
        kids = [k for k in a.get_possible_moves() if k.get_hash() == b.get_hash()]
        assert len(kids) == 1, f"not a child of the parent ({len(kids)} matches)"
        k = kids[0]
        assert (k.move_count, k.total_distance, k.move_type) == (b.move_count, b.total_distance, b.move_type)
        assert b.transporter == tp and b.temp_retrieve == tr and b.ti_enabled
        assert b.g_val == M * b.move_count + b.total_distance, "g_val = M * moves + distance"
        J += M * (b.move_count - a.move_count) + (b.total_distance - a.total_distance)
    f = path[-1]
    assert f.is_solved(), "last state is not solved"
    assert not any(s.is_solved() for s in path[:-1]), "an intermediate state is already solved"
    st = solver.stats
    assert st["status"] == "solved"
    assert (st["moves"], st["dist"]) == (f.move_count, f.total_distance)
    assert st["J"] == J == M * f.move_count + f.total_distance, (st["J"], J)
    assert st["n_tr"] == sum(1 for s in path if s.move_type == "TR")
    assert st["n_reloc"] + st["n_tr"] == len(path) - 2, "obstacle actions + 1 target move = states - 1"


# ----------------------------------------------------------------------
def test_route_matches_hd_relaxation():
    """Route cost matches the h_d relaxation (unit cells) and bounds it (multi-cell)."""
    rng = random.Random(11)
    n_unit = n_none = 0
    for _ in range(400):
        W, H, blocks = _random_instance(rng, unit=True)
        tp = rng.choice([INF, 400])
        s = _state(W, H, blocks, tp)
        path = MBPRSolver(W, H, M=M).route(s)
        hd = SearchSolver(W, H, M=M).heuristic(s)
        if path is None:
            assert hd == 999999, "MBP-R found no route but h_d is finite"
            n_none += 1
            continue
        cost, k, L = _route_cost(s, path)
        k_hd, L_hd = divmod(int(round(hd - M)), M)      # h_d = M * obstacles + length + M (target move), length < M
        assert (k, L) == (k_hd, L_hd), f"route (obstacles {k}, length {L}) != h_d relaxation ({k_hd}, {L_hd})"
        _, _, order = MBPRSolver(W, H, M=M).plan(s)
        assert len(order) == k, "with unit cells each new block is one step = order length"
        n_unit += 1
    assert n_unit >= 300 and n_none >= 5, (n_unit, n_none)
    # multi-cell: memoryless cost >= relaxation cost (each block counted once)
    n_multi = 0
    for _ in range(300):
        W, H, blocks = _random_instance(rng)
        tp = rng.choice([INF, 400])
        s = _state(W, H, blocks, tp)
        path = MBPRSolver(W, H, M=M).route(s)
        hd = SearchSolver(W, H, M=M).heuristic(s)
        if path is None:
            assert hd == 999999
            continue
        cost, _, _ = _route_cost(s, path)
        assert cost >= hd - M, (cost, hd - M)
        n_multi += 1
    print(f"  unit cells: {n_unit} match ({n_none} without route), multi-cell bound: {n_multi}")


def test_plan_legality():
    """Plans are legal: first 5 dev instances x 9 domains x 3 conditions plus 300 small random ones."""
    n = n_solved = 0
    for grid in GRIDS:
        for yor in YORS:
            for pid in range(1, 6):
                W, H, blocks = load_problem(_dev_path(grid, yor, pid))
                for tp, tr in ((INF, True), (400, True), (INF, False)):
                    sv = MBPRSolver(W, H, M=M)
                    path = sv.solve(blocks, tp, temp_retrieve=tr, ti_enabled=True)
                    n += 1
                    if path:
                        _check_plan(blocks, W, H, tp, tr, path, sv)
                        n_solved += 1
                    else:
                        assert sv.stats["status"] != "solved" and sv.stats["moves"] is None
    rng = random.Random(23)
    for _ in range(300):
        W, H, blocks = _random_instance(rng)
        tp, tr = rng.choice([INF, 400]), rng.random() < 0.8
        sv = MBPRSolver(W, H, M=M)
        path = sv.solve(blocks, tp, temp_retrieve=tr)
        n += 1
        if path:
            _check_plan(blocks, W, H, tp, tr, path, sv)
            n_solved += 1
    assert n_solved >= 200, n_solved
    print(f"  {n_solved}/{n} solved plans legal")


def test_handmade_cases():
    """Hand-made cases give the expected statuses and plans."""
    T = lambda x, y, w=1, h=1: Block(x, y, w, h, is_target=True, weight=1.0)
    O = lambda x, y, w=1, h=1, wt=100.0: Block(x, y, w, h, weight=wt)

    def run(W, H, blocks, tp=INF, tr=True):
        sv = MBPRSolver(W, H, M=M)
        path = sv.solve(blocks, tp, temp_retrieve=tr)
        if path:
            _check_plan(blocks, W, H, tp, tr, path, sv)
        return sv.stats, path

    # (a) success by relocation only: 5x3, column x=2 full of 1x1 obstacles; one moves out of the area
    st, path = run(5, 3, [T(0, 1), O(2, 0), O(2, 1), O(2, 2)])
    assert (st["status"], st["moves"], st["n_reloc"], st["n_tr"], st["n_obs"]) == ("solved", 2, 1, 0, 1), st
    # (b) TR needed: 5x1 corridor, no position outside the area, so temporary retrieval
    st, path = run(5, 1, [T(0, 0), O(2, 0)])
    assert (st["status"], st["moves"], st["dist"], st["n_tr"], st["n_reloc"]) == ("solved", 3, 6, 1, 0), st
    assert path[1].move_type == "TR" and len(path[1].blocks) == 1
    # without TR the same instance is stuck_no_space (it can move, but only inside the area)
    st, _ = run(5, 1, [T(0, 0), O(2, 0)], tr=False)
    assert (st["status"], st["cleared"], st["stuck_ti_reachable"]) == ("stuck_no_space", 0, True), st
    # (c) stuck_no_space (TR on): 6x4, rows 0 and 3 are unmovable walls, row 2 is free only at x=1.
    #     The vertical 1x2 obstacle can only go left (inside the area) and cannot exit the width-1 corridor.
    W, H = 6, 4
    walls = [(x, 0) for x in range(W)] + [(x, 3) for x in range(W)] + [(0, 2), (3, 2), (4, 2), (5, 2)]
    c = [T(0, 1), O(2, 1, 1, 2)] + [O(x, y, wt=900.0) for (x, y) in walls]
    st, _ = run(W, H, c, tp=400)
    assert (st["status"], st["cleared"], st["stuck_ti_reachable"]) == ("stuck_no_space", 0, True), st
    # (d) tie-breaking: 5x1, target 2x1, the exit footprint first overlaps B(3,0) and C(4,0); C (x+w=5) is closer
    #     to the exit and goes first regardless of block order; both are retrieved (TR), matching the A* optimum.
    for blk in ([T(0, 0, 2, 1), O(3, 0), O(4, 0)], [T(0, 0, 2, 1), O(4, 0), O(3, 0)]):
        st, path = run(5, 1, blk)
        assert (st["status"], st["n_tr"], st["moves"]) == ("solved", 2, 5), st
        assert [b.x for b in path[1].blocks if not b.is_target] == [3], "C in the exit column is retrieved first"
        _, _, order = MBPRSolver(5, 1, M=M).plan(_state(5, 1, blk, INF))
        assert [o[0] for o in order] == [4, 3], order
    astar = SearchSolver(5, 1, M=M).solve([T(0, 0, 2, 1), O(3, 0), O(4, 0)], transporter=INF,
                                            temp_retrieve=True, ti_enabled=True)
    assert astar and astar[-1].move_count == 5
    #     equal right edge: smaller y first (blocks (2,0) and (2,1) in the exit footprint of a 3x3 grid)
    _, _, order = MBPRSolver(3, 3, M=M).plan(_state(3, 3, [T(0, 0, 1, 2), O(2, 1), O(2, 0), O(1, 2, 2, 1)], INF))
    assert [(o[0], o[1]) for o in order[:2]] == [(2, 0), (2, 1)], order
    # (d') stuck_no_move, reachable but stuck (no legal move of that block): as (c) but row 2 at x=1 is also a wall;
    #     the obstacle at (1,1) is reachable via the free cell (2,1) but has no cell to move to.
    walls = [(x, 0) for x in range(W)] + [(x, 3) for x in range(W)] + [(0, 2), (2, 2), (3, 2), (4, 2), (5, 2)]
    d2 = [T(0, 1), O(1, 1, 1, 2)] + [O(x, y, wt=900.0) for (x, y) in walls]
    st, _ = run(W, H, d2, tp=400)
    assert (st["status"], st["cleared"], st["stuck_ti_reachable"]) == ("stuck_no_move", 0, True), st
    # (e) no_route: 5x3, column x=3 entirely unmovable walls (TP 400)
    st, path = run(5, 3, [T(0, 1)] + [O(3, y, wt=900.0) for y in range(3)], tp=400)
    assert path == [] and st["status"] == "no_route" and st["moves"] is None, st
    #     with TP infinity the same blocks are movable, so a route exists
    st, _ = run(5, 3, [T(0, 1)] + [O(3, y, wt=900.0) for y in range(3)], tp=INF)
    assert st["status"] == "solved", st
    print("  7 cases and 4 comparisons passed")


def test_soundness_vs_astar():
    """MBP-R moves >= A* optimal moves on small random instances."""
    rng = random.Random(37)
    n_cmp = n_eq = 0
    for _ in range(250):
        W, H, blocks = _random_instance(rng)
        tp = rng.choice([INF, 400])
        sv = MBPRSolver(W, H, M=M)
        path = sv.solve(blocks, tp)
        if not path:
            continue
        a = SearchSolver(W, H, M=M)
        opt = a.solve(blocks, algo="astar", transporter=tp, temp_retrieve=True, ti_enabled=True,
                      node_limit=50000, time_limit=20)
        assert a.stats["status"] not in ("exhausted", "infeasible"), "MBP-R solved it but A* reports no solution"
        if not opt:
            continue
        f, g = path[-1], opt[-1]
        assert f.move_count >= g.move_count, (f.move_count, g.move_count)
        assert sv.stats["J"] >= M * g.move_count + g.total_distance
        n_cmp += 1
        n_eq += f.move_count == g.move_count
    assert n_cmp >= 100, n_cmp
    print(f"  {n_cmp} compared, {n_eq} with optimal move count")


def test_regression_dev900():
    """All 900 development instances match the stored reference results."""
    sys.path.insert(0, ROOT)
    from psrp.runner import encode_path
    ref = {}
    for line in open(REF):
        r = json.loads(line)
        if r["algo"] == "mbpr":
            ref[(r["grid"], r["yor"], r["pid"])] = r
    assert len(ref) == 900, len(ref)
    t0 = time.time()
    mism = []
    for (grid, yor, pid), r in sorted(ref.items()):
        p = _dev_path(grid, yor, pid)
        assert hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] == r["file_sha"], f"instance file changed: {p}"
        W, H, blocks = load_problem(p)
        sv = MBPRSolver(W, H, M=M)
        path = sv.solve(blocks, INF, temp_retrieve=True, ti_enabled=True)
        st = sv.stats
        mine = {"status": st["status"], "moves": st["moves"], "dist": st["dist"],
                "path": encode_path(blocks, path) if path else None,
                "J": st["J"], "n_tr": st["n_tr"] if path else None}      # the runner counts n_tr from the path
        for k in ("n_obs", "n_reloc", "cleared", "stuck_ti_reachable"):
            mine[k] = st[k]
        theirs = {k: r.get(k) for k in mine}
        if mine != theirs:
            mism.append(((grid, yor, pid), mine, theirs))
    n_ok = len(ref) - len(mism)
    print(f"  {n_ok}/{len(ref)} match ({time.time() - t0:.1f}s)")
    assert not mism, f"{len(mism)} mismatches: {mism[:2]}"


def run_all_tests():
    tests = [("T1 route = h_d relaxation (unit cells)", test_route_matches_hd_relaxation),
             ("T2 plan legality", test_plan_legality),
             ("T3 hand-made cases", test_handmade_cases),
             ("T4 soundness (>= A* optimal moves)", test_soundness_vs_astar),
             ("T5 regression (dev 900 vs reference)", test_regression_dev900)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(f"Results: {passed} passed, {len(tests) - passed} failed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

"""Access-rule tests: with access="last" the transporter starts at the exit, then at the position where it last set a block down.

    python -m tests.test_access_rule

The default access="exit" (BFS from the exit before every move) keeps its original code path.
The state key of "last" includes the set of accessible blocks; the heuristic cache still uses the layout key.
Covers the rule itself, A* optimality, plan replay, runner, analysis, residuals, edge check and the run tools.
The locked test set (instances/test) is never read.
"""
import heapq
import json
import os
import random
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from psrp.block import Block                                   # noqa: E402
from psrp.game_state import GameState                          # noqa: E402
from psrp.problem_loader import load_problem, save_instance    # noqa: E402
from psrp.solver import SearchSolver                         # noqa: E402
from psrp.yard import Yard                                     # noqa: E402

M = 10000.0
INF = float("inf")


def S(blocks, W, H, access="last", tp=INF, tr=True, yard=None):
    return GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=True, move_type="Initial",
                     yard=yard, access=access)


def pos_set(state, idxs=None):
    idxs = state.movable_block_indices() if idxs is None else idxs
    return {(state.blocks[i].x, state.blocks[i].y) for i in idxs}


def child_moving(state, from_xy, to_xy):
    i = next(k for k, b in enumerate(state.blocks) if (b.x, b.y) == from_xy)
    for c in state.get_possible_moves():
        if c.move_type == "Move" and c.last_moved_block_index == i and (c.blocks[i].x, c.blocks[i].y) == to_xy:
            return c
    raise AssertionError(f"no move {from_xy} -> {to_xy} among the successors")


def pocket_case(a_x, b_x):
    """6x4, exit = right column x = 5. With A at x = 2, cells (1,0) and (1,1) form a free pocket cut off from the exit.
         x: 0 1 2 3 4 5
        y0  C . . A . B      (initial layout: A x=3, B x=5)
        y1  C . . A . .
        y2  D D . A . .
        y3  T T . . . .
    """
    return [Block(0, 3, 2, 1, True, 1.0),       # T target
            Block(0, 0, 1, 2, False, 60.0),     # C
            Block(0, 2, 2, 1, False, 60.0),     # D
            Block(a_x, 0, 1, 3, False, 60.0),   # A
            Block(b_x, 0, 1, 1, False, 60.0)]   # B


# ── T1 ────────────────────────────────────────────────────────────────────────
def test_t1_default_exit_and_key():
    blocks = pocket_case(3, 5)
    s = GameState(blocks, 6, 4, transporter=INF, temp_retrieve=True, ti_enabled=True)
    assert s.access == "exit"
    assert s.state_key() == s.get_hash()
    for c in s.get_possible_moves():
        assert c.access == "exit" and c.state_key() == c.get_hash()


# ── T2 ────────────────────────────────────────────────────────────────────────
def _dev_blocks(yor, pid, grid="10X10"):
    p = os.path.join(ROOT, "instances", "dev", grid, f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")
    return load_problem(p)


def test_t2_initial_and_tr_use_exit_region():
    rng = random.Random(3)
    n_tr = 0
    for yor in ("0.5", "0.7"):
        for pid in range(1, 9):
            W, H, blocks = _dev_blocks(yor, pid)
            l, e = S(blocks, W, H, "last"), S(blocks, W, H, "exit")
            assert l.movable_block_indices() == e.movable_block_indices()
            for _ in range(6):
                kids = l.get_possible_moves()
                if not kids:
                    break
                for k in kids:
                    if k.move_type == "TR":
                        n_tr += 1
                        ref = GameState(k.blocks, W, H, transporter=INF, temp_retrieve=True, ti_enabled=True)
                        assert k.movable_block_indices() == ref.movable_block_indices()
                l = rng.choice(kids)
    assert n_tr > 0


# ── T3-T5 hand cases ──────────────────────────────────────────────────────────
def test_t3_pocket_opened_by_placement():
    c1 = child_moving(S(pocket_case(3, 5), 6, 4), (3, 0), (2, 0))     # put A next to the pocket
    c2 = child_moving(S(pocket_case(2, 4), 6, 4), (4, 0), (5, 0))     # same layout, B moved
    assert c1.get_hash() == c2.get_hash()
    base = {(2, 0), (5, 0), (0, 3)}                                   # A, B (at exit), T
    assert pos_set(c2) == base, pos_set(c2)
    assert pos_set(c1) == base | {(0, 0), (0, 2)}, pos_set(c1)        # + C, D (pocket side)
    assert c1.state_key() != c2.state_key()
    e1 = child_moving(S(pocket_case(3, 5), 6, 4, "exit"), (3, 0), (2, 0))
    assert pos_set(e1) == base and e1.state_key() == e1.get_hash()


def test_t4_transporter_inside_pocket_only():
    c1 = child_moving(S(pocket_case(3, 5), 6, 4), (3, 0), (2, 0))
    c3 = child_moving(c1, (0, 0), (1, 0))                              # move C inside the pocket
    assert pos_set(c3) == {(1, 0), (0, 2)}, pos_set(c3)                # only C, D (B, T, A inaccessible)


def test_t5_region_touching_exit_reaches_all_exit_side_space():
    # 4x3: row 1 is blocked by Z (3 cells) + Y (exit cell), so the rows above and below are cut off inside the yard; both touch the exit column.
    blocks = [Block(0, 2, 1, 1, True, 1.0),     # T (lower row)
              Block(0, 0, 1, 1, False, 60.0),   # X (upper row)
              Block(0, 1, 3, 1, False, 60.0),   # Z
              Block(3, 1, 1, 1, False, 60.0)]   # Y (touches the exit)
    c = child_moving(S(blocks, 4, 3), (0, 0), (1, 0))
    want = {(1, 0), (0, 1), (3, 1), (0, 2)}
    assert pos_set(c) == want, pos_set(c)
    e = child_moving(S(blocks, 4, 3, "exit"), (0, 0), (1, 0))
    assert pos_set(e) == want


# ── T6 ────────────────────────────────────────────────────────────────────────
def test_t6_superset_along_exit_legal_moves():
    rng = random.Random(5)
    n_strict = 0
    for yor in ("0.5", "0.7"):
        for pid in range(1, 9):
            W, H, blocks = _dev_blocks(yor, pid)
            e, l = S(blocks, W, H, "exit"), S(blocks, W, H, "last")
            for _ in range(7):
                me, ml = set(e.movable_block_indices()), set(l.movable_block_indices())
                assert me <= ml, (yor, pid, me - ml)
                n_strict += me < ml
                ke = e.get_possible_moves()
                if not ke:
                    break
                k = rng.choice(ke)
                sig = (k.get_hash(), k.move_type, k.last_moved_block_index, k.move_count, k.total_distance)
                l = next(x for x in l.get_possible_moves()
                         if (x.get_hash(), x.move_type, x.last_moved_block_index, x.move_count, x.total_distance) == sig)
                e = k
    print(f"  states where last allows more blocks: {n_strict}")


# ── T7 ────────────────────────────────────────────────────────────────────────
def test_t7_state_key_permutation_invariant():
    c1 = child_moving(S(pocket_case(3, 5), 6, 4), (3, 0), (2, 0))
    order = [4, 2, 0, 3, 1]
    perm = [c1.blocks[i].copy() for i in order]
    q = GameState(perm, 6, 4, transporter=INF, temp_retrieve=True, ti_enabled=True,
                  last_moved=order.index(c1.last_moved_block_index), move_type="Move", access="last")
    assert q.state_key() == c1.state_key()
    assert pos_set(q) == pos_set(c1)


# ── T8 ────────────────────────────────────────────────────────────────────────
SIZES = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3)]


def rand_instance(rng, W=None, H=None, nmax=9):
    W = W or rng.randint(4, 7)
    H = H or rng.randint(3, 5)
    tw, th = rng.choice([(1, 1), (1, 2), (2, 1), (2, 2)])
    tx, ty = rng.randint(0, max(0, W // 2 - 1)), rng.randint(0, H - th)
    blocks = [Block(tx, ty, tw, th, True, 1.0)]
    occ = set(blocks[0].cells())
    for _ in range(rng.randint(2, nmax)):
        bw, bh = rng.choice(SIZES + [(1, 1)])
        if bw > W or bh > H:
            continue
        b = Block(rng.randint(0, W - bw), rng.randint(0, H - bh), bw, bh, False,
                  float(rng.choice([60, 150, 450, 800])))
        if set(b.cells()).isdisjoint(occ):
            blocks.append(b)
            occ |= set(b.cells())
    return W, H, blocks


def test_t8_general_path_matches_rect():
    rng = random.Random(8)
    for _ in range(120):
        W, H, blocks = rand_instance(rng)
        tp = rng.choice([INF, 400.0])
        a, b = S(blocks, W, H, "last", tp), S(blocks, W, H, "last", tp, yard=Yard.rect(W, H))
        for _ in range(8):
            assert a.movable_block_indices() == b.movable_block_indices()
            assert a.state_key() == b.state_key()
            ka, kb = a.get_possible_moves(), b.get_possible_moves()
            sa = [(k.state_key(), k.move_count, k.total_distance, k.move_type, k.last_moved_block_index) for k in ka]
            sb = [(k.state_key(), k.move_count, k.total_distance, k.move_type, k.last_moved_block_index) for k in kb]
            assert sa == sb
            if not ka:
                break
            j = rng.randrange(len(ka))
            a, b = ka[j], kb[j]
            assert b.access == "last" and b.yard is not None


# ── T9·T10 ────────────────────────────────────────────────────────────────────
def exhaustive_cost(blocks, W, H, tp, cap=300000):
    """Dijkstra over state keys (J = M*moves + distance). None if unsolvable, 'cap' if the cap is exceeded."""
    s0 = S(blocks, W, H, "last", tp)
    best = {s0.state_key(): 0.0}
    pq = [(0.0, 0, s0)]
    n = 0
    tie = 1
    while pq:
        j, _, s = heapq.heappop(pq)
        if j > best.get(s.state_key(), INF):
            continue
        if s.is_solved():
            return j
        n += 1
        if n > cap:
            return "cap"
        for k in s.get_possible_moves():
            jk = k.move_count * M + k.total_distance
            kk = k.state_key()
            if jk < best.get(kk, INF):
                best[kk] = jk
                heapq.heappush(pq, (jk, tie, k))
                tie += 1
    return None


def astar_cost(blocks, W, H, tp, access):
    sv = SearchSolver(W, H, M=M)
    path = sv.solve(blocks, algo="astar", transporter=tp, temp_retrieve=True, ti_enabled=True, access=access,
                    node_limit=10 ** 7, time_limit=120)
    if not path:
        return None, path
    f = path[-1]
    return f.move_count * M + f.total_distance, path


STRICT = []   # (W, H, blocks, tp, path_last), used by T10

# Fixed cases where last is cheaper (obstacles 60 t, TP inf)
#   1) 5x4: same moves, shorter distance (exit 70016 -> last 70010)
#   2) 6x5: one move fewer (exit 60009 -> last 50009)
FIXED_STRICT = [
    (5, 4, [(0, 3, 1, 1, True), (3, 1, 1, 3, False), (1, 1, 1, 3, False), (4, 1, 1, 3, False), (2, 0, 2, 1, False),
            (2, 2, 1, 1, False), (0, 0, 2, 1, False), (0, 1, 1, 2, False)], 70016.0, 70010.0),
    (6, 5, [(0, 3, 2, 1, True), (4, 0, 2, 1, False), (0, 1, 2, 1, False), (3, 1, 1, 3, False), (4, 2, 1, 2, False),
            (2, 3, 1, 2, False), (1, 0, 2, 1, False), (1, 2, 2, 1, False), (5, 2, 1, 3, False)], 60009.0, 50009.0),
]


def _fixed_blocks(spec):
    return [Block(x, y, w, h, t, 1.0 if t else 60.0) for x, y, w, h, t in spec]


def _small_cases():
    rng = random.Random(2026)
    for _ in range(160):
        W, H = rng.choice([(4, 3), (5, 3), (4, 4), (5, 4)])
        yield (W, H) + (rand_instance(rng, W, H, nmax=7)[2],) + (rng.choice([INF, 400.0]),)


def test_t9_astar_last_optimal_and_never_worse():
    STRICT.clear()
    for W, H, spec, want_e, want_l in FIXED_STRICT:
        blocks = _fixed_blocks(spec)
        cl, pl = astar_cost(blocks, W, H, INF, "last")
        ce, _ = astar_cost(blocks, W, H, INF, "exit")
        assert (ce, cl) == (want_e, want_l), (W, H, ce, cl)
        ex = exhaustive_cost(blocks, W, H, INF)
        assert ex == "cap" or ex == cl, (W, H, ex, cl)
        print(f"  fixed case {W}x{H}: exit {ce:.0f} -> last {cl:.0f} (exhaustive {ex})")
        STRICT.append((W, H, blocks, INF, pl))
    n_cmp = n_strict = 0
    for W, H, blocks, tp in _small_cases():
        ex = exhaustive_cost(blocks, W, H, tp)
        if ex == "cap":
            continue
        cl, pl = astar_cost(blocks, W, H, tp, "last")
        ce, _ = astar_cost(blocks, W, H, tp, "exit")
        assert cl == ex, (W, H, blocks, tp, cl, ex)
        if ce is not None:
            assert cl is not None and cl <= ce + 1e-9, (cl, ce)
            if cl < ce - 1e-9:
                n_strict += 1
                STRICT.append((W, H, blocks, tp, pl))
        n_cmp += 1
    print(f"  random comparisons {n_cmp}, instances where last is cheaper {n_strict}")
    assert n_cmp >= 100


def test_t10_replay_validator():
    import psrp.analysis as SV
    from psrp.runner import encode_path
    if not STRICT:
        test_t9_astar_last_optimal_and_never_worse()
    W, H, blocks, tp, path = STRICT[0]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "S1", "YOR0.5", "problem_1", "problem_1.txt")
        os.makedirs(os.path.dirname(p))
        save_instance(p, W, H, blocks, None)
        old = os.environ.get("PSRP_GEN_ROOT")
        os.environ["PSRP_GEN_ROOT"] = d
        try:
            row = {"set": "gen", "grid": "S1", "yor": "0.5", "pid": 1, "tr": True,
                   "tp": "inf" if tp == INF else str(int(tp)), "path": encode_path(blocks, path), "access": "last"}
            r = SV.replay_path(row)
            assert r["ok"] and r["error"] is None, r
            assert r["moves"] == path[-1].move_count and r["dist"] == path[-1].total_distance
            r2 = SV.replay_path(dict(row, access="exit"))
            assert not r2["ok"] and r2["error"] == "not_movable", r2
        finally:
            if old is None:
                os.environ.pop("PSRP_GEN_ROOT", None)
            else:
                os.environ["PSRP_GEN_ROOT"] = old


# ── T12 dominance pruning ─────────────────────────────────────────────────────
DOM_CASES = [("20X10", "0.7", 17), ("20X10", "0.7", 18), ("15X10", "0.7", 14), ("15X10", "0.5", 17)]


def test_t12_dominance_same_cost_fewer_expansions():
    """Dominance pruning under last gives the same cost as access_dominance = False with no more expansions."""
    from psrp.problem_loader import load_instance
    tot_on = tot_off = 0
    for g, y, p in DOM_CASES:
        W, H, blocks, _ = load_instance(os.path.join(ROOT, "instances", "dev", g, f"YOR{y}", f"problem_{p}",
                                                     f"problem_{p}.txt"))
        res = {}
        for dom in (True, False):
            sv = SearchSolver(W, H, M=M, lazy_proxy="tight")
            sv.access_dominance = dom
            path = sv.solve(blocks, algo="astar", transporter=INF, temp_retrieve=True, ti_enabled=True,
                            access="last", node_limit=10 ** 7, time_limit=120)
            assert path, (g, y, p, dom)
            res[dom] = (path[-1].move_count * M + path[-1].total_distance, sv.stats["nodes"])
        assert res[True][0] == res[False][0], (g, y, p, res)
        assert res[True][1] <= res[False][1], (g, y, p, res)
        tot_on += res[True][1]
        tot_off += res[False][1]
    print(f"  expansions total: pruning on {tot_on} / off {tot_off}")
    assert tot_on < tot_off


# ── T13-T15 state memory ──────────────────────────────────────────────────────
def test_t13_children_share_unmoved_blocks():
    """Successors copy only the moved block and share the rest with the parent; Block uses slots."""
    assert not hasattr(Block(0, 0, 1, 1), "__dict__")
    for access in ("exit", "last"):
        for yor, pid in (("0.5", 1), ("0.7", 2)):
            W, H, blocks = _dev_blocks(yor, pid)
            s = S(blocks, W, H, access)
            before = [(b.x, b.y) for b in s.blocks]
            kids = s.get_possible_moves()
            assert [(b.x, b.y) for b in s.blocks] == before
            for k in kids:
                if k.move_type == "Move":
                    i = k.last_moved_block_index
                    assert all(k.blocks[j] is s.blocks[j] for j in range(len(s.blocks)) if j != i)
                    assert k.blocks[i] is not s.blocks[i]
                else:
                    assert all(any(b is p for p in s.blocks) for b in k.blocks)


def test_t14_place_key_equivalent_to_hash():
    """place_key() induces the same equivalence classes as get_hash() and is at most 1/3 the size."""
    rng = random.Random(14)
    seen = {}
    for _ in range(300):
        W, H, blocks = rand_instance(rng)
        if rng.random() < 0.5 and len(blocks) > 2:      # add a block of an existing kind (size, weight)
            b = blocks[1]
            blocks = blocks + [Block(x, y, b.w, b.h, False, b.weight) for x in range(W) for y in range(H)
                               if all((x + c, y + r) not in set().union(*(q.cells() for q in blocks))
                                      for r in range(b.h) for c in range(b.w))
                               and x + b.w <= W and y + b.h <= H][:1]
        for perm in range(2):
            bl = blocks[:] if perm == 0 else rng.sample(blocks, len(blocks))
            st = GameState(bl, W, H, transporter=INF, temp_retrieve=True, ti_enabled=True)
            for k in [st] + st.get_possible_moves()[:5]:
                h, p = k.get_hash(), k.place_key()
                assert seen.setdefault(p, h) == h, "same place_key, different layout"
                assert sys.getsizeof(p) * 3 <= sys.getsizeof(h) + 120
    inv = {}
    for p, h in seen.items():
        assert inv.setdefault(h, p) == p, "same layout, different place_key"


def test_t15_state_memory_quarter():
    """Memory per successor (with layout key) on dev 20x10 YOR0.7 #3 (42 blocks) is <= 1/4 of the 7,450 B baseline."""
    import tracemalloc
    W, H, blocks = _dev_blocks("0.7", 3, grid="20X10")
    for access in ("exit", "last"):
        s = S(blocks, W, H, access)
        s.place_key()
        tracemalloc.start()
        a0 = tracemalloc.get_traced_memory()[0]
        kids = s.get_possible_moves()
        for k in kids:
            k.place_key()
        per = (tracemalloc.get_traced_memory()[0] - a0) / len(kids)
        tracemalloc.stop()
        print(f"  {access}: {len(kids)} successors, {per:.0f} B per state")
        assert per <= 7450 / 4, per


# ── T11 runner ────────────────────────────────────────────────────────────────
def test_t11_runner_records_access():
    import psrp.runner as rv
    r_old = {"file_sha": "x", "hd_impl": "dom"}
    assert rv._is_current(r_old, {"file_sha": "x", "algo": "astar"})
    assert not rv._is_current(r_old, {"file_sha": "x", "algo": "astar", "access": "last"})
    assert rv._is_current(dict(r_old, access="last"), {"file_sha": "x", "algo": "astar", "access": "last"})
    with tempfile.TemporaryDirectory() as d:
        pf = Path(d) / "one.json"
        pf.write_text(json.dumps({"10X10": {"0.5": [1]}}))
        out = Path(d) / "run"
        cmd = [sys.executable, "-m", "psrp.runner", "--set", "dev", "--grids", "10X10", "--yors", "0.5",
               "--pids_file", str(pf), "--algos", "astar", "--access", "last", "--layout", "logical",
               "--cores", str(min(os.sched_getaffinity(0))),
               "--max_concurrent", "1", "--mem_gb", "2", "--max_time", "60", "--checkpoints", "1", "--save_path",
               "--out_dir", str(out)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        rows = [json.loads(x) for x in open(out / "results.jsonl") if x.strip()]
        assert len(rows) == 1 and rows[0]["access"] == "last" and rows[0]["status"] == "solved", rows
        import psrp.analysis as SV
        assert SV.replay_path(rows[0])["ok"]


# ── T16, T17 reference-run mode ───────────────────────────────────────────────
def _run_runner(d, pids, extra):
    pf = Path(d) / "p.json"
    pf.write_text(json.dumps(pids))
    out = Path(d) / "run"
    cmd = [sys.executable, "-m", "psrp.runner", "--set", "dev", "--grids", ",".join(pids),
           "--yors", ",".join(sorted({y for v in pids.values() for y in v})), "--pids_file", str(pf),
           "--algos", "astar", "--access", "last", "--layout", "logical", "--cores", str(min(os.sched_getaffinity(0))),
           "--max_concurrent", "1", "--save_path", "--out_dir", str(out)] + extra
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    return [json.loads(x) for x in open(out / "results.jsonl") if x.strip()]


def test_t16_unlimited_time_mode():
    """--max_time 0 means no time limit; the row keeps max_time 0 and checkpoints accrue every --checkpoint_every seconds."""
    with tempfile.TemporaryDirectory() as d:
        rows = _run_runner(d, {"15X10": {"0.7": [3]}}, ["--max_time", "0", "--checkpoint_every", "1", "--mem_gb", "4"])
    assert len(rows) == 1, rows
    r = rows[0]
    assert r["status"] == "solved" and r["max_time"] == 0 and r["mem_gb"] == 4, r
    ts = [c["t"] for c in r["checkpoints"]]
    assert len(ts) >= 2 and ts[:2] == [1.0, 2.0], ts


def test_t17_unlimited_stops_at_memory_cap():
    """Without a time limit the run stops at the memory cap (mem_limit) and records the C* lower bound (lb_raw)."""
    with tempfile.TemporaryDirectory() as d:
        rows = _run_runner(d, {"20X10": {"0.7": [5]}}, ["--max_time", "0", "--checkpoint_every", "5", "--mem_gb", "0.3",
                                                     "--min_free_gb", "1", "--emergency_gb", "0.5"])
    r = rows[0]
    assert r["status"] == "mem_limit" and r["lb_raw"] is not None and r["lb_raw"] > 0, r
    assert r["max_time"] == 0 and r["peak_rss_mb"] >= 0.3 * 1024 * 0.9, r


# ── T18 residual extraction ───────────────────────────────────────────────────
def test_t18_residuals_replays_with_row_access():
    """Residuals replay the plan with the row access: a last-only plan works under last and gives replay:not_movable under exit."""
    import psrp.h_residuals as E
    from psrp.runner import encode_path
    if not STRICT:
        test_t9_astar_last_optimal_and_never_worse()
    W, H, blocks, tp, path = STRICT[0]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "S1", "YOR0.5", "problem_1", "problem_1.txt")
        os.makedirs(os.path.dirname(p))
        save_instance(p, W, H, blocks, None)
        old = os.environ.get("PSRP_GEN_ROOT")
        os.environ["PSRP_GEN_ROOT"] = d
        try:
            f = path[-1]
            task = {"set": "gen", "grid": "S1", "yor": "0.5", "pid": 1, "tp": "inf", "tr": True, "algo": "astar",
                    "M": M, "file_sha": None, "kind": "path", "path": encode_path(blocks, path),
                    "C_star": f.move_count * M + f.total_distance, "moves": f.move_count, "dist": f.total_distance,
                    "n_tr": sum(1 for s in path if s.move_type == "TR"), "ref_C": None, "access": "last"}
            recs, info = E.process_task(task)
            assert info["error"] is None and info["n_violation"] == 0, info
            assert len(recs) == len(task["path"]) and all(r["access"] == "last" for r in recs)
            _, info2 = E.process_task(dict(task, access="exit"))
            assert info2["error"] == "replay:not_movable", info2
        finally:
            if old is None:
                os.environ.pop("PSRP_GEN_ROOT", None)
            else:
                os.environ["PSRP_GEN_ROOT"] = old


# ── T19 edge check ────────────────────────────────────────────────────────────
def test_t19_edge_check_edges_under_last_rule():
    """Edge check under last: no violations, access recorded, and the independent A* gives the last optimum."""
    import types
    import psrp.edge_check as EC
    if not STRICT:
        test_t9_astar_last_optimal_and_never_worse()
    W, H, blocks, tp, path = STRICT[0]
    cfg = types.SimpleNamespace(astar_nodes=2000, astar_time=60.0, seed=1, astar_first=4, astar_random=6, walks=3,
                                walk_len=8, indep_nodes=200000, indep_time=60.0, indep_gen=2000000, legacy_states=4,
                                legacy_deadline=2.0, task_time=300.0,
                                caps={"reloc": 30, "tr": 15, "tgt": 15}, root_caps={"reloc": 100, "tr": 40, "tgt": 40})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "S1", "YOR0.5", "problem_1", "problem_1.txt")
        os.makedirs(os.path.dirname(p))
        save_instance(p, W, H, blocks, None)
        task = {"grid": "S1", "yor": "0.5", "pid": 1, "M": M, "tp": "inf", "tr": True, "path": p,
                "file_sha": EC.file_sha(p), "ref": None, "access": "last"}
        row = EC.run_task(task, cfg)
    assert row["status"] == "ok" and row["access"] == "last", row.get("status")
    assert sum(row["checks"].values()) > 0 and sum(row["viol"].values()) == 0, row["viol"]
    c_last = path[-1].move_count * M + path[-1].total_distance
    assert row["indep"]["C"] == c_last and row["astar"]["C"] == c_last, (row["indep"], row["astar"], c_last)


# ── T20 analysis: access rule and effort metrics ──────────────────────────────
def test_t20_stats_access_and_generated():
    """analysis records access in metadata, reports generated-count quantiles, and rejects input mixing access rules."""
    import csv
    with tempfile.TemporaryDirectory() as d:
        rows = _run_runner(d, {"10X10": {"0.3": [1, 2]}}, ["--max_time", "60", "--mem_gb", "2"])
        assert len(rows) == 2 and all(r["access"] == "last" for r in rows)
        res = Path(d) / "run" / "results.jsonl"
        out = Path(d) / "stats"
        r = subprocess.run([sys.executable, "-m", "psrp.analysis", "--in", str(res), "--out_dir", str(out),
                            "--n_boot", "50"], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        meta = json.load(open(out / "metadata.json"))
        assert meta["access"] == "last", meta.get("access")
        eff = list(csv.DictReader(open(out / "effort_summary.csv")))
        assert eff and all(k in eff[0] for k in ("generated_p50", "generated_p90", "generated_sum")), eff[0].keys()
        mixed = Path(d) / "mixed.jsonl"
        with open(mixed, "w") as f:
            f.write(json.dumps(rows[0]) + "\n")
            f.write(json.dumps({k: v for k, v in rows[1].items() if k != "access"}) + "\n")
        r2 = subprocess.run([sys.executable, "-m", "psrp.analysis", "--in", str(mixed), "--out_dir",
                             str(Path(d) / "stats2"), "--n_boot", "50"], cwd=ROOT, capture_output=True, text=True,
                            timeout=600)
        assert r2.returncode != 0 and "access rule" in (r2.stdout + r2.stderr), r2.stdout[-500:] + r2.stderr[-500:]


def test_t21_stats_reference_runs():
    """analysis --ref_in uses unlimited A* rows (max_time 0) only as reference values, replays their plans, and rejects other rows."""
    import csv
    pids = {"15X10": {"0.7": [3]}}
    with tempfile.TemporaryDirectory() as d:
        d1, d2 = Path(d) / "main", Path(d) / "ref"
        d1.mkdir()
        d2.mkdir()
        main = _run_runner(str(d1), pids, ["--max_time", "1", "--mem_gb", "2", "--checkpoints", "1"])
        ref = _run_runner(str(d2), pids, ["--max_time", "0", "--mem_gb", "4"])
        assert main[0]["status"] != "solved" and ref[0]["status"] == "solved", (main[0]["status"], ref[0]["status"])
        out = Path(d) / "stats"
        cmd = [sys.executable, "-m", "psrp.analysis", "--in", str(d1 / "run" / "results.jsonl"),
               "--ref_in", str(d2 / "run" / "results.jsonl"), "--out_dir", str(out), "--n_boot", "50"]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        gap = list(csv.DictReader(open(out / "unsolved_gap.csv")))
        assert len(gap) == 1 and gap[0]["C_src"] == "astar_unlimited", gap
        assert float(gap[0]["C"]) == ref[0]["J"] and gap[0]["cert_move_opt"] == "True", gap
        sr = [x for x in csv.DictReader(open(out / "solve_rates.csv")) if x["arm"] == "astar@inf"]
        assert sr and all(float(x["n_solved"]) == 0 for x in sr if "n_solved" in x), sr[:2]
        meta = json.load(open(out / "metadata.json"))
        assert meta["ref_audit"]["n_replayed"] == 1 and meta["ref_audit"]["n_fail"] == 0, meta.get("ref_audit")
        cmd_bad = cmd[:6] + [str(d1 / "run" / "results.jsonl")] + ["--out_dir", str(Path(d) / "s2"), "--n_boot", "50"]
        r2 = subprocess.run(cmd_bad, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r2.returncode != 0 and "max_time 0" in (r2.stdout + r2.stderr), r2.stderr[-500:]


# ── T22 target list of the reference run (run_tools unsolved-pids) ──
def test_t22_unsolved_pids_tool():
    """unsolved-pids lists instances whose last (algo, tp) row is not solved; other algos, TPs, rep 1 and copied rows are skipped."""
    rows = [dict(grid="10X10", yor="0.7", pid=1, algo="astar", tp="inf", status="solved"),
            dict(grid="10X10", yor="0.7", pid=2, algo="astar", tp="inf", status="time_limit"),
            dict(grid="10X10", yor="0.7", pid=3, algo="astar", tp="inf", status="mem_limit"),
            dict(grid="10X10", yor="0.7", pid=3, algo="astar", tp="400", status="solved"),
            dict(grid="15X10", yor="0.5", pid=7, algo="astar", tp="inf", status="hd_timeout"),
            dict(grid="15X10", yor="0.5", pid=8, algo="wa_1.05", tp="inf", status="time_limit"),
            dict(grid="15X10", yor="0.5", pid=9, algo="astar", tp="inf", status="time_limit"),
            dict(grid="15X10", yor="0.5", pid=9, algo="astar", tp="inf", status="solved"),
            dict(grid="20X10", yor="0.3", pid=4, algo="astar", tp="inf", status="time_limit", rep=1),
            dict(grid="10X10", yor="0.7", pid=2, algo="astar", tp="600", status="time_limit",
                 reused_from={"tp": "inf"})]
    with tempfile.TemporaryDirectory() as d:
        res, out = Path(d) / "results.jsonl", Path(d) / "pids.json"
        res.write_text("".join(json.dumps(r) + "\n" for r in rows))
        r = subprocess.run([sys.executable, "scripts/run_tools.py", "unsolved-pids", "--res", str(res),
                            "--algo", "astar", "--tp", "inf", "--out", str(out)], cwd=ROOT, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        assert json.load(open(out)) == {"10X10": {"0.7": [2, 3]}, "15X10": {"0.5": [7]}}, open(out).read()
        meta = json.load(open(str(out) + ".meta.json"))
        assert meta["n_unsolved"] == 3 and meta["by_status"] == {"time_limit": 1, "mem_limit": 1, "hd_timeout": 1}
        assert len(meta["source_sha256"]) == 64
        out6 = Path(d) / "p600.json"           # copied TP 600 rows are excluded
        r = subprocess.run([sys.executable, "scripts/run_tools.py", "unsolved-pids", "--res", str(res),
                            "--algo", "astar", "--tp", "600", "--out", str(out6)], cwd=ROOT, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 0 and json.load(open(out6)) == {}, r.stdout + r.stderr
        assert json.load(open(str(out6) + ".meta.json"))["n_reused_skipped"] == 1


def test_t23_stats_reference_aliases():
    """analysis --ref_in: copied rows (reused_from) use the reference solution of their source TP."""
    import csv
    pids = {"15X10": {"0.7": [3]}}
    with tempfile.TemporaryDirectory() as d:
        d1, d2 = Path(d) / "main", Path(d) / "ref"
        d1.mkdir()
        d2.mkdir()
        main = _run_runner(str(d1), pids, ["--max_time", "1", "--mem_gb", "2", "--checkpoints", "1"])
        _run_runner(str(d2), pids, ["--max_time", "0", "--mem_gb", "4"])
        res = d1 / "run" / "results.jsonl"
        with open(res, "a") as f:            # same shape as a copied row written by the runner (TP 600, source inf)
            f.write(json.dumps(dict(main[0], tp="600", reused_from={"tp": "inf"})) + "\n")
        out = Path(d) / "stats"
        r = subprocess.run([sys.executable, "-m", "psrp.analysis", "--in", str(res), "--ref_in",
                            str(d2 / "run" / "results.jsonl"), "--out_dir", str(out), "--n_boot", "50"],
                           cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        gap = {x["tp"]: x for x in csv.DictReader(open(out / "unsolved_gap.csv"))}
        assert set(gap) == {"inf", "600"}, gap
        assert gap["600"]["C_src"] == "astar_unlimited" and gap["600"]["C"] == gap["inf"]["C"], gap
        assert json.load(open(out / "metadata.json"))["ref_audit"]["n_alias"] == 1


def test_t24_residuals_cli_access_check():
    """--access of the residual command must equal the access rule of the input rows; otherwise it is refused."""
    with tempfile.TemporaryDirectory() as d:
        _run_runner(d, {"10X10": {"0.5": [1]}}, ["--max_time", "60", "--mem_gb", "2"])
        res = str(Path(d) / "run" / "results.jsonl")
        base = [sys.executable, "-m", "psrp.h_residuals", "--in", res, "--set", "dev", "--jobs", "1"]
        r = subprocess.run(base + ["--access", "last", "--out", str(Path(d) / "rule_last" / "r.jsonl")], cwd=ROOT,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        recs = [json.loads(x) for x in open(Path(d) / "rule_last" / "r.jsonl") if x.strip()]
        assert recs and all(x["access"] == "last" for x in recs)
        r2 = subprocess.run(base + ["--access", "exit", "--out", str(Path(d) / "rule_exit" / "r.jsonl")], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
        assert r2.returncode != 0 and "access rule" in (r2.stdout + r2.stderr), r2.stderr[-500:]


def test_t28_runner_refuses_mixed_access():
    """The runner stops if results.jsonl holds rows of another access rule (no access field = exit)."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "run"
        out.mkdir()
        old = json.dumps({"set": "dev", "grid": "10X10", "yor": 0.3, "pid": 1, "algo": "astar", "tp": "inf",
                          "status": "solved"}) + "\n"
        (out / "results.jsonl").write_text(old)
        try:
            _run_runner(d, {"10X10": {"0.3": [1]}}, ["--max_time", "30", "--mem_gb", "2"])
            raise AssertionError("ran in a folder holding rows of another access rule")
        except AssertionError as e:
            assert "access rule" in str(e) and "ran in a folder" not in str(e), str(e)[-1500:]
        assert (out / "results.jsonl").read_text() == old


def test_t29_unsolved_pids_expect_and_check_existing():
    """--expect_pids requires a valid last row per expected instance; --check_existing refuses a target list that differs."""
    rows = [dict(grid="10X10", yor="0.7", pid=1, algo="astar", tp="400", status="solved"),
            dict(grid="10X10", yor="0.7", pid=2, algo="astar", tp="400", status="time_limit"),
            dict(grid="10X10", yor="0.7", pid=3, algo="astar", tp="400", status="mem_pressure")]   # invalid = incomplete
    with tempfile.TemporaryDirectory() as d:
        res, out, exp = Path(d) / "results.jsonl", Path(d) / "pids_ref_400.json", Path(d) / "list_a.json"
        res.write_text("".join(json.dumps(r) + "\n" for r in rows))

        def run(*extra):
            return subprocess.run([sys.executable, "scripts/run_tools.py", "unsolved-pids", "--res", str(res),
                                   "--algo", "astar", "--tp", "400", "--out", str(out), *extra],
                                  cwd=ROOT, capture_output=True, text=True, timeout=120)
        exp.write_text(json.dumps({"10X10": {"0.7": [1, 2, 3, 4]}}))      # pid 3 invalid, pid 4 has no row
        r = run("--expect_pids", str(exp))
        assert r.returncode != 0 and "incomplete" in r.stderr and not out.exists(), r.stdout + r.stderr
        exp.write_text(json.dumps({"10X10": {"0.7": [1, 2]}}))             # unsolved pid 3 outside the expected list is also a target
        r = run("--expect_pids", str(exp))
        assert r.returncode == 0 and r.stdout.strip() == "2", r.stdout + r.stderr
        assert json.load(open(out)) == {"10X10": {"0.7": [2, 3]}}
        before = out.read_text()
        r = run("--expect_pids", str(exp), "--check_existing")             # same list passes, file unchanged
        assert r.returncode == 0 and r.stdout.strip() == "2" and out.read_text() == before, r.stdout + r.stderr
        res.write_text("".join(json.dumps(r) + "\n" for r in rows + [dict(rows[1], status="solved")]))
        r = run("--expect_pids", str(exp), "--check_existing")             # refused when changed results change the list
        assert r.returncode != 0 and "differs" in r.stderr and out.read_text() == before, r.stdout + r.stderr


def test_t33_make_pids_rest():
    """make_task_lists rest takes --from..set size per domain, is byte-deterministic, and rejects --n."""
    mp = [sys.executable, "scripts/make_task_lists.py"]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "list_b.json"
        r = subprocess.run(mp + ["rest", "--set", "test", "--from", "301", "--out", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        obj = json.load(open(out))
        assert sorted(obj) == ["10X10", "15X10", "20X10"] and all(sorted(v) == ["0.3", "0.5", "0.7"] for v in obj.values())
        assert all(ps == list(range(301, 1001)) for v in obj.values() for ps in v.values()), "must be 301..1000"
        first = out.read_bytes()
        meta = json.load(open(str(out) + ".meta.json"))
        assert meta["kind"] == "rest" and "301..1000" in meta["rule"] and meta["source"] is None
        r = subprocess.run(mp + ["rest", "--set", "test", "--from", "301", "--out", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and out.read_bytes() == first, "same input must give the same bytes"
        r = subprocess.run(mp + ["rest", "--set", "test", "--from", "301", "--n", "50", "--out", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode != 0, "rest must reject --n"
        out2 = Path(d) / "dev.json"
        r = subprocess.run(mp + ["rest", "--set", "dev", "--from", "11", "--domains", "10X10:0.7", "--out", str(out2)],
                           cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        assert json.load(open(out2)) == {"10X10": {"0.7": list(range(11, 101))}}


def test_t35_unsolved_pids_multiple_expect():
    """With several --expect_pids, every listed instance needs a valid last row."""
    rows = [dict(grid="10X10", yor="0.7", pid=p, algo="astar", tp="400", status=st)
            for p, st in ((1, "solved"), (2, "time_limit"), (301, "solved"), (302, "mem_limit"))]
    with tempfile.TemporaryDirectory() as d:
        res, out = Path(d) / "results.jsonl", Path(d) / "pids_ref_400.json"
        list_a, list_b = Path(d) / "list_a.json", Path(d) / "list_b.json"
        res.write_text("".join(json.dumps(r) + "\n" for r in rows))
        list_a.write_text(json.dumps({"10X10": {"0.7": [1, 2, 3]}}))             # no row for 3 -> incomplete (first list)
        list_b.write_text(json.dumps({"10X10": {"0.7": [301, 302]}}))           # second list complete

        def run(*extra):
            return subprocess.run([sys.executable, "scripts/run_tools.py", "unsolved-pids", "--res", str(res),
                                   "--algo", "astar", "--tp", "400", "--out", str(out), *extra],
                                  cwd=ROOT, capture_output=True, text=True, timeout=120)
        r = run("--expect_pids", str(list_a), "--expect_pids", str(list_b))          # looking only at the last list would pass
        assert r.returncode == 2 and "10X10/0.7/3" in r.stderr and not out.exists(), r.stdout + r.stderr
        list_b.write_text(json.dumps({"10X10": {"0.7": [301, 302, 303]}}))      # no row for 303 in the second list
        list_a.write_text(json.dumps({"10X10": {"0.7": [1, 2]}}))
        r = run("--expect_pids", str(list_a), "--expect_pids", str(list_b))
        assert r.returncode == 2 and "10X10/0.7/303" in r.stderr and not out.exists(), r.stdout + r.stderr
        list_b.write_text(json.dumps({"10X10": {"0.7": [301, 302]}}))
        r = run("--expect_pids", str(list_a), "--expect_pids", str(list_b))
        assert r.returncode == 0 and r.stdout.strip() == "2", r.stdout + r.stderr
        assert json.load(open(out)) == {"10X10": {"0.7": [2, 302]}}


def test_t36_open_min_key_monotone_in_expansions():
    """The OPEN minimum key (lb_raw at node_limit n) is non-decreasing in n and <= C*, and reruns are deterministic.

    Checked for access (exit, last) x hd_impl (dom, legacy) x lazy (on, off) on 3 dev problems."""
    cases = [("0.7", 5, "10X10"), ("0.7", 11, "10X10"), ("0.7", 14, "15X10")]
    n_checked = 0
    for yor, pid, grid in cases:
        W, H, blocks = _dev_blocks(yor, pid, grid)
        combos = [(a, i, l) for a in ("exit", "last") for i in ("dom", "legacy") for l in (True, False)]
        if grid != "10X10":                                 # legacy and eager are slow on 15x10: dom only
            combos = [(a, "dom", l) for a in ("exit", "last") for l in (True, False)]
        for access, hd_impl, lazy in combos:
            if True:
                if True:
                    def run(n):
                        sv = SearchSolver(W, H, M=M, hd_impl=hd_impl)
                        path = sv.solve(blocks, algo="astar", transporter=INF, temp_retrieve=True, ti_enabled=True,
                                        access=access, node_limit=n, time_limit=600, lazy=lazy)
                        return sv.stats, path
                    st, path = run(10 ** 7)
                    assert st["status"] == "solved" and path, (grid, yor, pid, access, hd_impl, lazy, st["status"])
                    cstar = path[-1].move_count * M + path[-1].total_distance
                    n_full = st["nodes"]
                    budgets = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if n < n_full]
                    prev = -1.0
                    for n in budgets:
                        s2, p2 = run(n)
                        assert s2["status"] == "node_limit" and s2["nodes"] == n, (n, s2["status"], s2["nodes"])
                        lb = s2["lb_raw"]
                        assert lb is not None and lb >= prev - 1e-9, (grid, yor, pid, access, hd_impl, lazy, n, prev, lb)
                        assert lb <= cstar + 1e-9, (n, lb, cstar)
                        prev = lb
                        n_checked += 1
                    s3, _ = run(budgets[-1])                       # same n -> same bound (determinism)
                    assert s3["lb_raw"] == prev, (s3["lb_raw"], prev)
                    assert prev <= cstar + 1e-9
    print(f"  {n_checked} monotonicity checks (10x10: 2 problems x 8 combos; 15x10: 1 problem x 4 combos), 0 violations")
    assert n_checked >= 100


def _exhaustive_cost_yard(blocks, yard, tp, cap=300000):
    s0 = S(blocks, yard.w, yard.h, "last", tp, yard=yard)
    best = {s0.state_key(): 0.0}
    pq, n, tie = [(0.0, 0, s0)], 0, 1
    while pq:
        j, _, s = heapq.heappop(pq)
        if j > best.get(s.state_key(), INF):
            continue
        if s.is_solved():
            return j
        n += 1
        if n > cap:
            return "cap"
        for k in s.get_possible_moves():
            jk, kk = k.move_count * M + k.total_distance, k.state_key()
            if jk < best.get(kk, INF):
                best[kk] = jk
                heapq.heappush(pq, (jk, tie, k))
                tie += 1
    return None


def _astar_cost_yard(blocks, yard, tp, access):
    sv = SearchSolver(yard.w, yard.h, M=M, yard=yard)
    path = sv.solve(blocks, algo="astar", transporter=tp, temp_retrieve=True, ti_enabled=True, access=access,
                    node_limit=10 ** 7, time_limit=120)
    if not path:
        return None, path
    f = path[-1]
    return f.move_count * M + f.total_distance, path


def test_t32_general_yards_last_rule():
    """General yards under last: (a) accessible set of last contains that of exit along exit-legal moves; (b) A*(last) = exhaustive Dijkstra <= A*(exit)."""
    from tests.test_generality import general_yards, random_general_instance, L3S
    rng = random.Random(32)
    n_cmp = n_strict = n_incl = 0
    for yard in general_yards():
        for _ in range(10):
            blocks = random_general_instance(rng, yard, L3S)
            W, H = yard.w, yard.h
            e, l = S(blocks, W, H, "exit", 400.0, yard=yard), S(blocks, W, H, "last", 400.0, yard=yard)
            for _ in range(6):                                      # (a) inclusion
                me, ml = set(e.movable_block_indices()), set(l.movable_block_indices())
                assert me <= ml, ([g.name for g in yard.gates], me - ml)
                n_incl += 1
                ke = e.get_possible_moves()
                if not ke:
                    break
                k = rng.choice(ke)
                sig = (k.get_hash(), k.move_type, k.last_moved_block_index, k.move_count, k.total_distance)
                l = next(x for x in l.get_possible_moves()
                         if (x.get_hash(), x.move_type, x.last_moved_block_index, x.move_count, x.total_distance) == sig)
                e = k
            ex = _exhaustive_cost_yard(blocks, yard, 400.0)         # (b) cost
            if ex == "cap":
                continue
            cl, _ = _astar_cost_yard(blocks, yard, 400.0, "last")
            ce, _ = _astar_cost_yard(blocks, yard, 400.0, "exit")
            assert cl == ex, ([g.name for g in yard.gates], cl, ex)
            if ce is not None:
                assert cl is not None and cl <= ce + 1e-9, (cl, ce)
                n_strict += cl < ce - 1e-9
            n_cmp += 1
    print(f"  general yards: inclusion checks {n_incl}, cost comparisons {n_cmp}, instances where last is cheaper {n_strict}")
    assert n_cmp >= 30


# ── T37 time cap of the reference run ─────────────────────────────────────────
def test_t37_ref_run_time_cap():
    """runner --ref_run records max_time and mem_gb even with a time cap; analysis --ref_in counts such rows as time-cap open."""
    pids = {"15X10": {"0.7": [3]}}
    with tempfile.TemporaryDirectory() as d:
        d1, d2 = Path(d) / "main", Path(d) / "ref"
        d1.mkdir()
        d2.mkdir()
        main = _run_runner(str(d1), pids, ["--max_time", "1", "--mem_gb", "2", "--checkpoints", "1"])
        ref = _run_runner(str(d2), pids, ["--max_time", "1", "--mem_gb", "3", "--checkpoints", "1", "--ref_run"])
        assert "max_time" not in main[0] and "mem_gb" not in main[0], main[0]
        r = ref[0]
        assert r["max_time"] == 1 and r["mem_gb"] == 3, r
        assert r["status"] in ("time_limit", "hd_timeout") and r["lb_raw"] is not None, r
        out = Path(d) / "stats"
        cmd = [sys.executable, "-m", "psrp.analysis", "--in", str(d1 / "run" / "results.jsonl"),
               "--ref_in", str(d2 / "run" / "results.jsonl"), "--out_dir", str(out), "--n_boot", "50"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        a = json.load(open(out / "metadata.json"))["ref_audit"]
        assert a["n_time_cap"] == 1 and a["n_other"] == 0 and a["time_caps"] == [1.0], a


def run_all_tests():
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: int(kv[0].split("_")[1][1:])
                                       if kv[0].startswith("test_t") else 0)
             if n.startswith("test_") and callable(f)]
    ok = True
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception:
            ok = False
            print(f"[FAIL] {name}")
            traceback.print_exc()
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

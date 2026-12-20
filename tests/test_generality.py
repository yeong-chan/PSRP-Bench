"""Tests of the general path (experimental): non-rectangular yards, polyomino blocks, several gates.

    python -m tests.test_generality

T1 blocks and yards / T2 file format / T3 forced general path on rectangles = rectangular path / T4 h_d, h_0 /
T5 feasibility / T6 MBP-R / T7 generator / T8 runner and statistics.
"""
import os
import random
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp.block import Block, make_shape, rect_offsets, shape_key   # noqa: E402
from psrp.yard import Gate, Yard                                      # noqa: E402

M = 10000.0


def gate(name, d, cells):
    return Gate(name, d, frozenset(cells))


def small_L():
    """Small L-shaped yard: 6x4 box, upper arm 6x2 + right arm 3x2 (x 3-5, y 2-3); notch x 0-2, y 2-3."""
    blocked = {(x, y) for x in range(3) for y in range(2, 4)}
    G = {"S": gate("S", "S", ((x, 3) for x in range(3, 6))),
         "W": gate("W", "W", ((0, y) for y in range(2))),
         "Si": gate("Si", "S", ((x, 1) for x in range(3))),
         "Wi": gate("Wi", "W", ((3, y) for y in range(2, 4)))}
    return blocked, G


# T1 blocks and yards
def test_t1a_block_rect_unchanged():
    b = Block(2, 3, 3, 2, weight=7.0)
    assert b.shape is None and b.area == 6
    assert b.offsets() == rect_offsets(3, 2) == ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))
    assert b.cells() == {(2 + c, 3 + r) for r in range(2) for c in range(3)}
    c = b.copy()
    assert c == b and c is not b


def test_t1b_make_shape():
    w, h, offs = make_shape({(5, 5), (5, 6), (6, 6)})          # L3
    assert (w, h) == (2, 2) and offs == ((0, 0), (0, 1), (1, 1))
    b = Block(0, 0, w, h, shape=offs, weight=1.0)
    assert b.area == 3 and b.cells() == {(0, 0), (0, 1), (1, 1)}
    assert shape_key(2, offs) == (1 << 0) | (1 << 2) | (1 << 3)
    try:
        make_shape({(0, 0), (1, 1)})
        raise AssertionError("accepted a shape that is not 4-connected")
    except ValueError:
        pass


def test_t1c_yard_validation_and_exit_table():
    y = Yard.rect(4, 3)
    assert y.n_cells() == 12 and y.gate_cells == frozenset((3, r) for r in range(3))
    tab = y.exit_table(rect_offsets(2, 1))
    assert set(tab) == {(2, 0), (2, 1), (2, 2)} and all(opts == ((0, frozenset()),) for opts in tab.values())
    try:
        Yard(4, 3, (), [gate("bad", "E", [(2, 0)])])           # east neighbour (3,0) is inside the yard, so not a gate cell
        raise AssertionError("accepted an invalid gate cell")
    except ValueError:
        pass
    blocked, G = small_L()
    L = Yard(6, 4, blocked, [G["Si"], G["Wi"]])
    t1 = L.exit_table(rect_offsets(1, 1))
    assert (0, 1) in t1 and (3, 3) in t1 and (3, 2) in t1     # below an Si cell and left of a Wi cell is the notch
    # A 2x1 block on the lower row of the upper arm, overlapping the right arm, cannot leave through Si.
    t2 = L.exit_table(rect_offsets(2, 1))
    assert (2, 1) not in t2 and (1, 1) in t2


def test_t1d_lane_and_distances():
    y = Yard.rect(4, 3)
    _, _, L3 = make_shape({(0, 0), (0, 1), (1, 1)})            # L3 with the upper right empty
    tab = y.exit_table(L3)
    assert tab[(2, 1)] == ((0, frozenset({(3, 1)})),)          # origin (2,1): cells (2,1),(2,2),(3,2), lane (3,1)
    d = y.origin_dist(rect_offsets(1, 1))
    assert d[(0, 0)] == 3 and d[(3, 2)] == 0
    gd = y.cell_dist_to_gate(0)
    assert gd[(0, 1)] == 3 and gd[(3, 0)] == 0


# T2 file format
from psrp.problem_loader import load_problem, load_instance, save_instance   # noqa: E402


def test_t2a_old_format_roundtrip_and_yard_none():
    p = os.path.join(ROOT, "instances", "dev", "10X10", "YOR0.5", "problem_1", "problem_1.txt")
    gw, gh, b1 = load_problem(p)
    gw2, gh2, b2, yard = load_instance(p)
    assert (gw, gh, b1) == (gw2, gh2, b2) and yard is None
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "x", "x.txt")
        save_instance(q, gw, gh, b1, None)
        assert open(q, "rb").read() == open(p, "rb").read()


def test_t2b_new_format_roundtrip():
    blocked, G = small_L()
    yard = Yard(6, 4, blocked, [G["S"], G["W"]])
    _, _, L3 = make_shape({(0, 0), (0, 1), (1, 1)})
    blocks = [Block(3, 2, 2, 2, True, 1.0, L3), Block(0, 0, 2, 1, False, 120.5), Block(4, 0, 1, 2, False, 99.25)]
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "p", "p.txt")
        save_instance(q, 6, 4, blocks, yard)
        gw, gh, b, y2 = load_instance(q)
        assert (gw, gh) == (6, 4) and b == blocks
        assert y2.blocked == yard.blocked and [(g.name, g.d, g.cells) for g in y2.gates] == \
            [(g.name, g.d, g.cells) for g in yard.gates]


def test_t2c_load_problem_rejects_new_format():
    """load_problem refuses a general-yard file instead of silently reading it as a rectangle with gate E."""
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "p", "p.txt")
        save_instance(q, 4, 3, [Block(0, 0, 1, 1, True, 1.0), Block(2, 0, 1, 1, False, 60.0)], Yard.rect(4, 3))
        try:
            load_problem(q)
            raise AssertionError("load_problem silently read a general-yard file")
        except ValueError:
            pass


# T3 forced general path on rectangles = rectangular path
from psrp.game_state import GameState, slide_path   # noqa: E402

RELEASE_BLOCK_SIZES = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]


def rand_rect_instance(rng):
    """Random rectangular instance (plain format); returns (W, H, blocks, tp)."""
    W, H = rng.choice([(5, 4), (6, 5), (7, 5), (8, 6)])
    occ, blocks = set(), []
    tw, th = rng.choice([(1, 1), (1, 2), (2, 1), (2, 2)])
    tx, ty = rng.randint(0, W // 2 - 1), rng.randint(0, H - th)
    blocks.append(Block(tx, ty, tw, th, True, 1.0))
    occ |= blocks[0].cells()
    for _ in range(rng.randint(3, 9)):
        bw, bh = rng.choice(RELEASE_BLOCK_SIZES[:5])
        bx, by = rng.randint(0, W - bw), rng.randint(0, H - bh)
        b = Block(bx, by, bw, bh, False, float(rng.choice([60, 150, 450, 800])))
        if b.cells().isdisjoint(occ):
            blocks.append(b)
            occ |= b.cells()
    tp = rng.choice([float("inf"), 400.0, False])
    return W, H, blocks, tp


def pair_states(blocks, W, H, tp, tr=True, ti=True):
    a = GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=ti)
    b = GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=ti, yard=Yard.rect(W, H))
    return a, b


def succ_sig(k):
    return (k.get_hash(), k.move_count, k.total_distance, k.move_type, k.last_moved_block_index)


def assert_same_state(a, b):
    assert a.get_hash() == b.get_hash()
    assert a.is_solved() == b.is_solved()
    assert a.movable_block_indices() == b.movable_block_indices()
    for i in range(len(a.blocks)):
        ra, rb = a._get_reachable_positions(i), b._get_reachable_positions(i)
        assert ra == rb, (i, ra, rb)
        assert sorted(a.exit_dists(i, ra)) == sorted(b.exit_dists(i, rb))
        assert a.exit_items(i, ra) == b.exit_items(i, rb)
        for (x, y, _) in ra[:3]:
            assert a.is_exit_at(i, x, y) == b.is_exit_at(i, x, y)
            assert slide_path(a, i, (x, y)) == slide_path(b, i, (x, y))
    ma, mb = a.get_possible_moves(), b.get_possible_moves()
    assert [succ_sig(k) for k in ma] == [succ_sig(k) for k in mb]
    return ma, mb


def test_t3a_random_walks_equal():
    rng = random.Random(7)
    for _ in range(150):
        W, H, blocks, tp = rand_rect_instance(rng)
        for tr in (True, False):
            for ti in (True, False):
                a, b = pair_states(blocks, W, H, tp, tr, ti)
                for _ in range(8):
                    ma, mb = assert_same_state(a, b)
                    if not ma:
                        break
                    j = rng.randrange(len(ma))
                    a, b = ma[j], mb[j]
                    assert a.yard is None and b.yard is not None


def test_t3b_v4_dev_states_equal():
    rng = random.Random(11)
    for yor in ("0.5", "0.7"):
        for pid in range(1, 11):
            p = os.path.join(ROOT, "instances", "dev", "10X10", f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")
            W, H, blocks = load_problem(p)
            a, b = pair_states(blocks, W, H, float("inf"))
            for _ in range(5):
                ma, mb = assert_same_state(a, b)
                if not ma:
                    break
                j = rng.randrange(len(ma))
                a, b = ma[j], mb[j]


def test_t3c_polyomino_exit_lane():
    """An L3 target touching face E is not solved while a block sits on its lane cell (3,1)."""
    _, _, L3 = make_shape({(0, 0), (0, 1), (1, 1)})
    y = Yard.rect(4, 3)
    t = Block(2, 1, 2, 2, True, 1.0, L3)                       # cells (2,1),(2,2),(3,2), lane (3,1)
    s_block = GameState([t, Block(3, 1, 1, 1, False, 60.0)], 4, 3, transporter=float("inf"), yard=y)
    s_free = GameState([t, Block(0, 0, 1, 1, False, 60.0)], 4, 3, transporter=float("inf"), yard=y)
    assert not s_block.is_solved() and s_free.is_solved()
    # The lane block touches gate cell (3,1), so the transporter can reach it.
    assert 1 in s_block.movable_block_indices()


def test_t3d_ti_seeds_from_all_gates():
    """Small L with only gate Si: the transporter enters from the notch side."""
    blocked, G = small_L()
    y = Yard(6, 4, blocked, [G["Si"]])
    s = GameState([Block(3, 3, 1, 1, True, 1.0), Block(0, 0, 1, 1, False, 60.0), Block(5, 0, 1, 1, False, 60.0)],
                  6, 4, transporter=float("inf"), yard=y)
    assert s.movable_block_indices() == [0, 1, 2]
    # Blocking the right arm with 3x1 and 2x1 blocks disconnects the target at (5,3) from the Si free region.
    s2 = GameState([Block(5, 3, 1, 1, True, 1.0), Block(3, 2, 3, 1, False, 60.0), Block(3, 3, 2, 1, False, 60.0)],
                   6, 4, transporter=float("inf"), yard=y)
    assert 0 not in s2.movable_block_indices()


# T4 h_d, h_0 on general yards
from psrp.solver import SearchSolver   # noqa: E402


def hd(state, impl, mode="hd"):
    sv = SearchSolver(state.w, state.h, M=M, hd_impl=impl, heuristic_mode=mode)
    return sv.heuristic(state)


def test_t4a_rect_forced_general_hd_equal():
    rng = random.Random(23)
    for _ in range(120):
        W, H, blocks, tp = rand_rect_instance(rng)
        a, b = pair_states(blocks, W, H, tp)
        for _ in range(6):
            if not a.is_solved():
                for impl in ("dom", "legacy"):
                    assert hd(a, impl) == hd(b, impl), (impl, a.get_hash())
                assert hd(a, "dom", "h0") == hd(b, "dom", "h0")
            ma, mb = a.get_possible_moves(), b.get_possible_moves()
            if not ma:
                break
            j = rng.randrange(len(ma))
            a, b = ma[j], mb[j]


def test_t4b_rect_forced_general_search_equal():
    for yor in ("0.5", "0.7"):
        for pid in range(1, 5):
            p = os.path.join(ROOT, "instances", "dev", "10X10", f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")
            W, H, blocks = load_problem(p)
            for algo in ("astar", "wa_1.2"):
                out = []
                for yard in (None, Yard.rect(W, H)):
                    sv = SearchSolver(W, H, M=M, lazy_proxy="tight", yard=yard)
                    path = sv.solve(blocks, algo=algo, transporter=float("inf"), temp_retrieve=True,
                                    node_limit=400)
                    out.append((sv.stats["status"], sv.stats["nodes"], sv.stats["hd_calls"],
                                [(s.move_count, s.total_distance, s.get_hash()) for s in path]))
                assert out[0] == out[1], (yor, pid, algo)


def random_general_instance(rng, yard, shapes):
    """Small random instance on yard; shapes = candidate polyomino offsets (empty = rectangles only)."""
    opts = [((1, 1), None), ((1, 2), None), ((2, 1), None)] + \
        [((max(a for a, _ in s) + 1, max(b for _, b in s) + 1), s) for s in shapes]
    while True:
        occ, blocks = set(), []
        (tw, th), ts = rng.choice(opts)
        offs = ts or rect_offsets(tw, th)
        origins = [(x, y) for y in range(yard.h) for x in range(yard.w) if yard.fits(offs, x, y)]
        tx, ty = rng.choice(origins)
        blocks.append(Block(tx, ty, tw, th, True, 1.0, ts))
        occ |= blocks[0].cells()
        for _ in range(rng.randint(2, 5)):
            (bw, bh), bs = rng.choice(opts)
            bo = bs or rect_offsets(bw, bh)
            org = [(x, y) for y in range(yard.h) for x in range(yard.w) if yard.fits(bo, x, y)]
            bx, by = rng.choice(org)
            b = Block(bx, by, bw, bh, False, float(rng.choice([60, 150, 500])), bs)
            if b.cells().isdisjoint(occ):
                blocks.append(b)
                occ |= b.cells()
        s = GameState(blocks, yard.w, yard.h, transporter=400.0, temp_retrieve=True, yard=yard)
        if not s.is_solved():
            return blocks


def general_yards():
    blocked, G = small_L()
    return [Yard(6, 4, blocked, [G["S"]]), Yard(6, 4, blocked, [G["S"], G["W"]]),
            Yard(6, 4, blocked, [G["Si"]]), Yard(6, 4, blocked, [G["Si"], G["Wi"]]),
            Yard(5, 4, (), [gate("E", "E", ((4, y) for y in range(4))), gate("S", "S", ((x, 3) for x in range(5)))]),
            Yard.rect(5, 4)]


L3S = [make_shape(c)[2] for c in ({(0, 0), (0, 1), (1, 1)}, {(1, 0), (0, 1), (1, 1)},
                                  {(0, 0), (1, 0), (0, 1)}, {(0, 0), (1, 0), (1, 1)})]


def test_t4c_general_dom_equals_legacy():
    rng = random.Random(31)
    for yard in general_yards():
        for _ in range(40):
            blocks = random_general_instance(rng, yard, L3S)
            s = GameState(blocks, yard.w, yard.h, transporter=400.0, temp_retrieve=True, yard=yard)
            for _ in range(6):
                if not s.is_solved():
                    assert hd(s, "dom") == hd(s, "legacy"), s.get_hash()
                ms = s.get_possible_moves()
                if not ms:
                    break
                s = ms[rng.randrange(len(ms))]


def test_t4d_bounds_and_consistency_general():
    """0 <= h_0 <= h_d, edge h(p) <= c + h(c), and h(c) >= h(p) - M on non-target edges."""
    rng = random.Random(37)
    for yard in general_yards():
        for _ in range(30):
            blocks = random_general_instance(rng, yard, L3S)
            sv = SearchSolver(yard.w, yard.h, M=M, yard=yard)
            s = GameState(blocks, yard.w, yard.h, transporter=400.0, temp_retrieve=True, yard=yard)
            hp = sv._h(s)
            h0 = 0.0 if s.is_solved() else hd(s, "dom", "h0")
            assert 0 <= h0 <= hp + 1e-9
            for c in s.get_possible_moves():
                hc = sv._h(c)
                cost = M * (c.move_count - s.move_count) + (c.total_distance - s.total_distance)
                if hp < 999999:
                    assert hp <= cost + hc + 1e-9, (s.get_hash(), c.get_hash())
                ti = c.last_moved_block_index
                if c.move_type == "TR" or not s.blocks[ti].is_target:
                    if hp < 999999 and hc < 999999:
                        assert hc >= hp - M - 1e-9


def test_t4e_target_at_exit_lane_blocked():
    """Target already at the exit origin with one lane block: true cost M + 1, h_d = M."""
    _, _, L3 = make_shape({(0, 0), (0, 1), (1, 1)})
    y = Yard.rect(4, 3)
    blocks = [Block(2, 1, 2, 2, True, 1.0, L3), Block(3, 1, 1, 1, False, 60.0)]
    s = GameState(blocks, 4, 3, transporter=float("inf"), temp_retrieve=True, yard=y)
    for impl in ("dom", "legacy"):
        assert hd(s, impl) == M, impl
    sv = SearchSolver(4, 3, M=M, yard=y)
    path = sv.solve(blocks, algo="astar", transporter=float("inf"), temp_retrieve=True)
    assert (path[-1].move_count, path[-1].total_distance) == (1, 1)


def test_t4f_gate_narrower_than_target():
    """A 1x3 target cannot leave through a width-2 gate E, only through S."""
    narrowE = gate("E", "E", [(4, 0), (4, 1)])
    fullS = gate("S", "S", ((x, 3) for x in range(5)))
    blocks = [Block(1, 0, 1, 3, True, 1.0), Block(3, 0, 1, 1, False, 60.0)]
    y_both = Yard(5, 4, (), [narrowE, fullS])
    s = GameState(blocks, 5, 4, transporter=float("inf"), temp_retrieve=True, yard=y_both)
    for impl in ("dom", "legacy"):
        assert hd(s, impl) == M + 1, impl            # one cell down (origin y 0 -> 1)
    y_e = Yard(5, 4, (), [narrowE])
    s2 = GameState(blocks, 5, 4, transporter=float("inf"), temp_retrieve=True, yard=y_e)
    for impl in ("dom", "legacy"):
        assert hd(s2, impl) == 999999, impl
    sv = SearchSolver(5, 4, M=M, yard=y_e)
    assert sv.solve(blocks, algo="astar", transporter=float("inf"), temp_retrieve=True) == []
    assert sv.stats["status"] == "infeasible"


# T5 feasibility
from psrp.feasibility import classify   # noqa: E402


def test_t5a_rect_forced_general_classify_equal():
    rng = random.Random(41)
    for _ in range(60):
        W, H, blocks, _ = rand_rect_instance(rng)
        a = classify(blocks, W, H, 400.0, node_cap=4000)
        b = classify(blocks, W, H, 400.0, node_cap=4000, yard=Yard.rect(W, H))
        assert a == b, (a, b)


def test_t5b_monotone_in_gates():
    """Adding gates never reduces feasibility."""
    rng = random.Random(43)
    blocked, G = small_L()
    pairs = [(Yard(6, 4, blocked, [G["S"]]), Yard(6, 4, blocked, [G["S"], G["W"]])),
             (Yard(6, 4, blocked, [G["Si"]]), Yard(6, 4, blocked, [G["Si"], G["Wi"]]))]
    for y1, y2 in pairs:
        for _ in range(40):
            blocks = random_general_instance(rng, y1, L3S)
            l1, _ = classify(blocks, 6, 4, 400.0, node_cap=20000, yard=y1)
            l2, _ = classify(blocks, 6, 4, 400.0, node_cap=20000, yard=y2)
            if l1.startswith("feasible"):
                assert l2.startswith("feasible"), (l1, l2)


# T6 MBP-R
from psrp.mbpr import MBPRSolver   # noqa: E402


def mbpr_sig(sv, path):
    return (sv.stats["status"], sv.stats["moves"], sv.stats["dist"], [s.get_hash() for s in path])


def test_t6a_rect_forced_general_mbpr_equal():
    for yor in ("0.5", "0.7"):
        for pid in range(1, 21):
            p = os.path.join(ROOT, "instances", "dev", "10X10", f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")
            W, H, blocks = load_problem(p)
            a, b = MBPRSolver(W, H, M=M), MBPRSolver(W, H, M=M, yard=Yard.rect(W, H))
            pa = a.solve(blocks, transporter=float("inf"), temp_retrieve=True)
            pb = b.solve(blocks, transporter=float("inf"), temp_retrieve=True)
            assert mbpr_sig(a, pa) == mbpr_sig(b, pb), (yor, pid)


def test_t6b_general_mbpr_legal_and_not_better_than_astar():
    rng = random.Random(47)
    for yard in general_yards():
        for _ in range(25):
            blocks = random_general_instance(rng, yard, L3S)
            sv = MBPRSolver(yard.w, yard.h, M=M, yard=yard)
            path = sv.solve(blocks, transporter=400.0, temp_retrieve=True)
            if not path:
                continue
            for p, c in zip(path, path[1:]):
                assert c.get_hash() in {k.get_hash() for k in p.get_possible_moves()}
            assert path[-1].is_solved()
            a = SearchSolver(yard.w, yard.h, M=M, yard=yard)
            ap = a.solve(blocks, algo="astar", transporter=400.0, temp_retrieve=True, node_limit=20000)
            if ap:
                assert path[-1].g_val >= M * ap[-1].move_count + ap[-1].total_distance - 1e-9


# T7 generator
import importlib.util   # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "generate_general_yards", os.path.join(ROOT, "scripts", "generate_general_yards.py"))
GEN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GEN)


def first_layout(family, yor, seed):
    blocks = None
    while blocks is None:
        blocks = GEN.create_layout(random.Random(seed), family, yor)
        seed += 1
    return blocks


def test_t7a_catalog():
    assert len(GEN.notched_shapes(2, 2)) == 4
    assert len(GEN.notched_shapes(3, 2)) == 12 and len(GEN.notched_shapes(2, 3)) == 12
    assert len(GEN.notched_shapes(3, 3)) == 22
    for (w, h), shapes in GEN.CATALOG.items():
        for s in shapes:
            assert make_shape(s)[:2] == (w, h) and 3 <= len(s) < w * h


def test_t7b_layouts_valid_and_deterministic():
    for fam in ("R", "L", "P"):
        a = GEN.create_layout(random.Random(5), fam, 0.5)
        b = GEN.create_layout(random.Random(5), fam, 0.5)
        assert a == b
        blocks = first_layout(fam, 0.5, 5)
        yard = GEN.yard_of(fam, GEN.FAMILY[fam][1])
        occ = set()
        for bl in blocks:
            assert all(yard.inside(c) for c in bl.cells()) and bl.cells().isdisjoint(occ)
            occ |= bl.cells()
        assert sum(bl.area for bl in blocks) <= int(yard.n_cells() * 0.5)
        if fam == "P":
            assert any(bl.shape is not None for bl in blocks)
        else:
            assert all(bl.shape is None for bl in blocks)


def test_t7c_written_conditions_use_general_path_and_pair():
    """Every condition file has @gate (so a yard is built) and conditions of one family share block lines."""
    with tempfile.TemporaryDirectory() as d:
        blocks = first_layout("L", 0.5, 9)
        GEN.write_conditions(d, "L", 0.5, 1, blocks)
        seen = []
        for cond in ("Le1", "Le2", "Li1", "Li2"):
            gw, gh, b, yard = load_instance(os.path.join(d, cond, "YOR0.5", "problem_1", "problem_1.txt"))
            assert yard is not None and [g.name for g in yard.gates] == list(GEN.CONDITIONS[cond][1])
            seen.append(b)
        assert all(x == seen[0] for x in seen)
        GEN.write_conditions(d, "R", 0.5, 1, [Block(0, 0, 1, 2, True, 1.0), Block(5, 5, 2, 2, False, 300.0)])
        _, _, _, y = load_instance(os.path.join(d, "R1", "YOR0.5", "problem_1", "problem_1.txt"))
        assert y is not None and y.is_default_rect()


def test_t7d_r_and_p_trivial_under_union():
    """R and P layouts must be non-trivial under the E + S union; the target at (0,0) is walled off from E but reaches S."""
    blocks = [Block(0, 0, 1, 1, True, 1.0)] + [Block(1, y, 1, 1, False, 60.0) for y in range(10)]
    assert GEN.FAMILY["R"][1] == ("E", "S_R") and GEN.FAMILY["P"][1] == ("E", "S_R")
    assert not GEN.is_trivial(blocks, GEN.yard_of("R", ("E",)))
    assert GEN.accept(blocks, "R") == (False, "trivial")
    assert GEN.accept(blocks, "P") == (False, "trivial")


# T8 runner and statistics
def test_t8a_encode_replay_roundtrip_general():
    """A general-path solution encoded by runner.encode_path replays through analysis.apply_move (same moves, distance)."""
    from psrp.runner import encode_path
    from psrp.analysis import apply_move
    rng = random.Random(53)
    for yard in general_yards():
        for _ in range(15):
            blocks = random_general_instance(rng, yard, L3S)
            sv = SearchSolver(yard.w, yard.h, M=M, yard=yard)
            path = sv.solve(blocks, algo="astar", transporter=400.0, temp_retrieve=True, node_limit=20000)
            if not path:
                continue
            s = GameState(blocks, yard.w, yard.h, transporter=400.0, temp_retrieve=True, yard=yard)
            cur = list(range(len(blocks)))
            for bi, nx, ny in encode_path(blocks, path):
                k = cur.index(bi)
                s, err = apply_move(s, k, nx, ny)
                assert err is None, err
                if nx == -1:
                    cur.pop(k)
            assert s.is_solved()
            assert (s.move_count, s.total_distance) == (path[-1].move_count, path[-1].total_distance)


def test_t8b_runner_no_alias_across_gate_sets():
    """The same layout under Le1 and Le2 gives two distinct runner tasks."""
    import psrp.runner as R
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        GEN.write_conditions(d, "L", 0.5, 1, first_layout("L", 0.5, 3))
        old = os.environ.get("PSRP_GEN_ROOT")
        os.environ["PSRP_GEN_ROOT"] = d
        try:
            assert R.set_dir("gen") == Path(d)
            tasks, aliases = R.build_tasks("gen", ["Le1", "Le2"], ["0.5"], 1, ["astar"], ["inf"], True)
        finally:
            if old is None:
                os.environ.pop("PSRP_GEN_ROOT")
            else:
                os.environ["PSRP_GEN_ROOT"] = old
        assert len(tasks) == 2 and not aliases


def test_t8c_make_solver_passes_yard():
    import psrp.runner as R
    y = Yard.rect(5, 4)
    for algo in ("astar", "wa_1.2", "mbpr", "astar_h0"):
        s, _, _ = R.make_solver(algo, 5, 4, M, y)
        assert s.yard is y


def test_t8d_edge_check_indep_search_lane_move_not_pruned():
    """edge_check.indep_search: clearing the lane block (cost M + 1) must not be pruned because of the target's
    other gate (W face, cost M + 4)."""
    from psrp.edge_check import indep_search
    _, _, L3 = make_shape({(0, 0), (0, 1), (1, 1)})
    y = Yard(6, 5, (), [gate("E", "E", ((5, r) for r in range(5))), gate("W", "W", ((0, r) for r in range(5)))])
    blocks = [Block(4, 1, 2, 2, True, 1.0, L3),        # target cells (4,1),(4,2),(5,2), E lane (5,1)
              Block(5, 1, 1, 1, False, 60.0),          # lane block; one cell up to (5,0)
              Block(4, 3, 1, 1, False, 900.0)]         # a wall at TP 400; the target cannot go down to another E position
    s0 = GameState(blocks, 6, 5, transporter=400.0, temp_retrieve=True, ti_enabled=True,
                   move_type="Initial", yard=y)
    assert not s0.is_solved()
    ti = s0.get_target_index()
    assert min(d for _, _, d in s0.exit_items(ti, s0._get_reachable_positions(ti))) == 4
    r = indep_search(s0, M, 6, 5000, 30.0, 100000)
    assert r["status"] == "solved" and r["C"] == M + 1, r


def test_t8e_edge_check_no_false_violations_polyomino_lane():
    """edge_check: rectangle-only premises (P3a, P6, non-target edges never reach the goal) give no false violations
    on polyomino lane states; consistency (P1) and the tight bound (P2) are still checked."""
    import types
    import psrp.edge_check as EC
    _, _, L3 = make_shape({(0, 0), (0, 1), (1, 1)})
    y = Yard(6, 5, (), [gate("E", "E", ((5, r) for r in range(5))), gate("W", "W", ((0, r) for r in range(5)))])
    blocks = [Block(4, 1, 2, 2, True, 1.0, L3), Block(5, 1, 1, 1, False, 60.0),
              Block(4, 3, 1, 1, False, 900.0), Block(1, 0, 2, 1, False, 120.0)]
    cfg = types.SimpleNamespace(astar_nodes=300, astar_time=20.0, seed=1, astar_first=4, astar_random=6, walks=3,
                                walk_len=8, indep_nodes=5000, indep_time=10.0, indep_gen=100000, legacy_states=6,
                                legacy_deadline=2.0, task_time=120.0,
                                caps={"reloc": 30, "tr": 15, "tgt": 15}, root_caps={"reloc": 100, "tr": 40, "tgt": 40})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "S1", "YOR0.5", "problem_1", "problem_1.txt")
        save_instance(p, 6, 5, blocks, y)
        task = {"grid": "S1", "yor": "0.5", "pid": 1, "M": M, "tp": "400", "tr": True, "path": p,
                "file_sha": EC.file_sha(p), "ref": None}
        row = EC.run_task(task, cfg)
    assert row["status"] == "ok", row.get("status")
    assert sum(row["checks"].values()) > 0
    assert sum(row["viol"].values()) == 0, row["viol"]


def run_all_tests():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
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

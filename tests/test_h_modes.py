"""Tests for the weak heuristic modes SearchSolver(heuristic_mode="h0" | "zero").

    python -m tests.test_h_modes

h_0(s) = M + (W - t_w - x_t) if the target is not at the exit, else 0; h_zero = 0. Only the development set is read.
  T1 admissibility order: 0 = h_zero <= h_0 <= h_d on initial and random-walk states (incl. TR) of the dev domains,
     and h(s) <= J* - g(s) along optimal paths of small instances (all three modes).
  T2 consistency: no violation of h(p) <= c(p, c) + h(c), nor of the tight lazy bound h(c) >= h(p) - M for
     non-target moves and TR, over all child edges of dev walk states and easy-problem optimal paths.
  T3 same optimum: A*/h_0 and A*/zero (lazy and eager) match A*/h_d and exact UCS; early-exit counterexample.
  T4 runner names: astar_h0 / astar_zero map to heuristic_mode, lazy evaluation with tight bound; _lg rejected.
"""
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
from psrp.solver import SearchSolver, H_MODES    # noqa: E402
from tests.test_lexicographic import random_instance, ucs   # noqa: E402

INF = float("inf")
GRIDS = ("10X10", "15X10", "20X10")
YORS = ("0.3", "0.5", "0.7")
TPS = (INF, 600.0, 400.0)
MS = (100.0, 10000.0)


def _dev(grid, yor, pid):
    """Load a development-set problem (the test set is never read)."""
    p = os.path.join(ROOT, "instances", "dev", grid, f"YOR{yor}", f"problem_{pid}", f"problem_{pid}.txt")
    return load_problem(p)


def hval(mode, state, W, H, M):
    """h as used by the search (_h, 0 at goal); a fresh solver per call avoids memo effects."""
    return SearchSolver(W, H, M=M, heuristic_mode=mode)._h(state)


def _walk(state, rng, steps, p_tr=0.3):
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


def _edge(p, c, M):
    return (c.move_count - p.move_count) * M + (c.total_distance - p.total_distance)


def _moves_target(p, c):
    if c.move_type == "TR":
        return False
    i = c.last_moved_block_index
    return i is not None and c.blocks[i].is_target


def _solve(blocks, W, H, mode, M=10000.0, tr=True, lazy=True, tp=INF, time_limit=60, node_limit=10 ** 7):
    s = SearchSolver(W, H, M=M, lazy_proxy="tight", heuristic_mode=mode)
    path = s.solve(blocks, algo="astar", transporter=tp, temp_retrieve=tr, ti_enabled=True,
                   node_limit=node_limit, time_limit=time_limit, lazy=lazy)
    return path, s.stats


def _mdj(path, M):
    f = path[-1]
    return f.move_count, f.total_distance, f.move_count * M + f.total_distance


# T1: admissibility order
def test_admissible_order():
    rng = random.Random(20261006)
    n = bad = n_tr = n_goal = 0
    for grid in GRIDS:
        for yor in YORS:
            for pid in (1, 2):
                W, H, blocks = _dev(grid, yor, pid)
                for tp in TPS:
                    for tr in (True, False):
                        s0 = GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=True)
                        for st in [s0] + _walk(s0, rng, 6):
                            n_tr += len(st.blocks) < len(blocks)
                            n_goal += st.is_solved()
                            for M in MS:
                                hz, h0, hd = (hval(m, st, W, H, M) for m in ("zero", "h0", "hd"))
                                n += 1
                                if not (hz == 0.0 and 0.0 <= h0 <= hd):
                                    bad += 1
                                    print(f"  violation {grid} {yor} #{pid} tp {tp} tr {tr} M {M}: zero {hz} h0 {h0} hd {hd}")
                                if st.is_solved():
                                    assert h0 == 0.0 and hd == 0.0
                                else:
                                    t = st.get_target_block()
                                    assert h0 == M + (W - t.w - t.x), (h0, M, W, t.w, t.x)
    print(f"  dev state x M comparisons {n} (states with fewer blocks after TR {n_tr}, goal states {n_goal}), violations {bad}")
    assert bad == 0 and n > 1000

    # optimal paths of small instances: h(s) <= h*(s) = J* - g(s)
    rng = random.Random(7)
    n_path = n_states = 0
    while n_path < 40:
        inst = random_instance(rng)
        if inst is None:
            continue
        blocks, W, H = inst
        for M in MS:
            path, st = _solve(blocks, W, H, "hd", M=M, node_limit=200000)
            if not path:
                continue
            J = _mdj(path, M)[2]
            for s in path:
                g = s.move_count * M + s.total_distance
                for mode in H_MODES:
                    v = hval(mode, s, W, H, M)
                    assert v <= J - g + 1e-9, (mode, M, v, J - g)
                n_states += 1
        n_path += 1
    print(f"  optimal paths of {n_path} problems x 2 M values, {n_states} states: no violation of h <= J* - g (hd, h0, zero)")


# T2: consistency
def test_consistency_edges():
    rng = random.Random(20261007)
    cnt = {"edges": 0, "target": 0, "goal": 0, "tr": 0, "nontarget": 0}
    bad = []

    def check(p, W, H):
        ch = p.get_possible_moves()
        for M in MS:
            hp = {m: hval(m, p, W, H, M) for m in ("h0", "zero")}
            for c in ch:
                e = _edge(p, c, M)
                assert e > 0
                tgt = _moves_target(p, c)
                if M == MS[-1]:
                    cnt["edges"] += 1
                    cnt["target"] += tgt
                    cnt["goal"] += c.is_solved()
                    cnt["tr"] += c.move_type == "TR"
                    cnt["nontarget"] += not tgt
                for m in ("h0", "zero"):
                    hc = hval(m, c, W, H, M)
                    if hp[m] > e + hc + 1e-9:
                        bad.append(("consistency", m, M, hp[m], e, hc))
                    if not tgt and hc < hp[m] - M - 1e-9:
                        bad.append(("tight_lb", m, M, hp[m], hc))
                    if m == "h0" and not tgt and hc != hp[m]:
                        bad.append(("h0_changed_nontarget", M, hp[m], hc))

    for grid in GRIDS:
        for yor in YORS:
            for pid in (3, 4):
                W, H, blocks = _dev(grid, yor, pid)
                for tp in TPS:
                    for tr in (True, False):
                        s0 = GameState(blocks, W, H, transporter=tp, temp_retrieve=tr, ti_enabled=True)
                        for p in [s0] + _walk(s0, rng, 3):
                            if not p.is_solved():
                                check(p, W, H)
    # also check states on A*(h_d) optimal paths of easy dev problems so exit-reaching edges are included
    for pid in (1, 2, 4, 5):
        W, H, blocks = _dev("10X10", "0.3", pid)
        for tr in (True, False):
            path, _ = _solve(blocks, W, H, "hd", tr=tr)
            for p in path[:-1]:
                check(p, W, H)
    print(f"  edges {cnt['edges']} (x 2 M values): target moves {cnt['target']} (reaching exit {cnt['goal']}), "
          f"non-target moves and TR {cnt['nontarget']} (TR {cnt['tr']}). violations {len(bad)}")
    for b in bad[:10]:
        print("   ", b)
    assert not bad
    assert cnt["goal"] > 0 and cnt["tr"] > 0 and cnt["target"] > cnt["goal"]


# T3: same optimum
def _counterexample():
    """Instance of tests.test_lexicographic.test_early_exit_counterexample (108-cell detour vs clearing one block)."""
    W, H = 20, 10
    free = {(x, 0) for x in range(17)} | {(19, 0), (0, 1), (18, 1)}
    for c in range(0, 19, 2):
        free |= {(c, y) for y in range(2, 10)}
    for k, c in enumerate(range(1, 18, 2)):
        free.add((c, 9) if k % 2 == 0 else (c, 2))
    free.add((19, 2))
    blocks = [Block(17, 0, 1, 1, is_target=True, weight=100), Block(18, 0, 1, 1, weight=100)]
    blocks += [Block(x, y, 1, 1, weight=100) for x in range(W) for y in range(H)
               if (x, y) not in free and (x, y) not in ((17, 0), (18, 0))]
    return blocks, W, H


def test_same_optimum():
    # (a) small random instances vs exact UCS
    rng = random.Random(20261008)
    checked = tries = 0
    while checked < 60 and tries < 2000:
        tries += 1
        inst = random_instance(rng)
        if inst is None:
            continue
        blocks, W, H = inst
        for tr in (True, False):
            lex = ucs(blocks, W, H, key=lambda m, d: (m, d), tr=tr)
            if lex is None:
                continue
            j100 = ucs(blocks, W, H, key=lambda m, d: 100 * m + d, tr=tr)
            for mode, lazy in (("hd", True), ("h0", True), ("h0", False), ("zero", True), ("zero", False)):
                p1, _ = _solve(blocks, W, H, mode, M=10000.0, tr=tr, lazy=lazy, node_limit=300000)
                p2, _ = _solve(blocks, W, H, mode, M=100.0, tr=tr, lazy=lazy, node_limit=300000)
                if lex == "infeasible":
                    assert not p1 and not p2, (mode, lazy, tr)
                    continue
                assert p1 and _mdj(p1, 10000.0)[:2] == lex, (mode, lazy, tr, p1 and _mdj(p1, 10000.0), lex)
                assert p2 and _mdj(p2, 100.0)[2] == 100 * j100[0] + j100[1], (mode, lazy, tr)
            checked += 1
    print(f"  small instances {checked} (TR on and off each): h_d (lazy), h_0, zero (lazy/eager) x 2 M values match the exact optimum")
    assert checked >= 60

    # (b) early-exit counterexample (M = 10,000: one long move (1, 108)). h_0 = M + 2 != M + 108, so the early exit
    #     must not fire and normal expansion must find (1, 108). zero is omitted (UCS does not finish in 60 s with
    #     ~5,000 children per node; it skips the early-exit check anyway); M = 100 (J 203) is run for h_d only.
    blocks, W, H = _counterexample()
    p, _ = _solve(blocks, W, H, "hd", M=100.0)
    assert _mdj(p, 100.0)[2] == 203, _mdj(p, 100.0)
    for mode in ("hd", "h0"):
        p, _ = _solve(blocks, W, H, mode, M=10000.0)
        assert p and _mdj(p, 10000.0)[:2] == (1, 108), (mode, p and _mdj(p, 10000.0))
    print("  early-exit counterexample: h_d M=100 J 203, h_d and h_0 M=10,000 (1, 108)")

    # (c) easy dev problems (TP inf, TR on, M = 10,000): h0 on 7 problems, zero on 1 (the one UCS solves in 60 s)
    rows = []
    cases = [("10X10", "0.3", pid, ("h0", "zero") if pid == 1 else ("h0",)) for pid in (1, 2, 4, 5)]
    cases += [("10X10", "0.5", pid, ("h0",)) for pid in (1, 2, 3)]
    for grid, yor, pid, modes in cases:
        W, H, blocks = _dev(grid, yor, pid)
        ref, st_ref = _solve(blocks, W, H, "hd")
        assert ref, (grid, yor, pid)
        for mode in modes:
            for lazy in (True, False):
                t0 = time.time()
                p, st = _solve(blocks, W, H, mode, lazy=lazy)
                assert p, (grid, yor, pid, mode, lazy, st["status"])
                assert _mdj(p, 10000.0) == _mdj(ref, 10000.0), (grid, yor, pid, mode, lazy)
                if mode == "zero" and lazy:
                    assert st["requeued"] == 0, st["requeued"]
                if lazy:
                    rows.append(f"{grid}/{yor}#{pid} {mode} {st['nodes']}/{st_ref['nodes']} ({time.time() - t0:.1f}s)")
    print(f"  easy dev problems, same solution (expansions mode/h_d): {'; '.join(rows)}")


# T4: runner names
def test_runner_names():
    from psrp.runner import make_solver, algo_impl, algo_h_mode, validate_algos
    for algo, mode in (("astar_h0", "h0"), ("astar_zero", "zero"), ("astar", "hd"), ("astar_lg", "hd"),
                       ("wa_1.05", "hd"), ("gbfs_lg", "hd")):
        s, name, lazy = make_solver(algo, 10, 10, 10000.0)
        assert s.heuristic_mode == mode and algo_h_mode(algo) == mode, (algo, s.heuristic_mode)
        if algo.startswith("astar"):
            assert name == "astar" and lazy and s.lazy_proxy == "tight", (algo, name, lazy, s.lazy_proxy)
    assert algo_impl("astar_h0") is None and algo_impl("astar_zero") is None and algo_impl("mbpr") is None
    assert algo_impl("astar") == "dom" and algo_impl("astar_lg") == "legacy"
    assert algo_h_mode("mbpr") is None
    assert validate_algos(["astar", "astar_h0", "astar_zero", "mbpr", "astar_lg", "wa_1.5_lg"]) is None
    for bad in ("astar_h0_lg", "astar_zero_lg", "mbpr_lg"):
        assert validate_algos([bad]) is not None, bad
    try:
        SearchSolver(5, 5, heuristic_mode="nope")
        raise AssertionError("invalid heuristic_mode was accepted")
    except ValueError:
        pass
    print("  astar_h0 / astar_zero -> heuristic_mode h0 / zero, lazy + tight bound, hd_impl null, _lg rejected")


def run_all_tests():
    tests = [("T1 admissibility order 0 = h_zero <= h_0 <= h_d <= h*", test_admissible_order),
             ("T2 consistency and tight lazy bound (dev edges)", test_consistency_edges),
             ("T3 same optimum (UCS check, early-exit counterexample, dev)", test_same_optimum),
             ("T4 runner names (astar_h0, astar_zero)", test_runner_names)]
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

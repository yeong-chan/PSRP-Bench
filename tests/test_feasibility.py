"""Tests for psrp.feasibility. Run: python -m tests.test_feasibility"""
import glob
import os
import random
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp.block import Block                       # noqa: E402
from psrp.feasibility import classify, relaxed_ok, _reaches_exit, peel   # noqa: E402
from psrp.game_state import GameState              # noqa: E402
from psrp.problem_loader import load_problem       # noqa: E402
from psrp.solver import SearchSolver             # noqa: E402


def _sig(b):
    return (b.x, b.y, b.w, b.h, round(b.weight, 2))


def test_tr_condition_matches_move_generation():
    """The TR condition of peel equals the TR children of get_possible_moves (300 random states)."""
    random.seed(3)
    paths = sorted(glob.glob(os.path.join(ROOT, "instances", "dev", "*", "YOR*", "problem_*", "problem_*.txt")))
    checked = 0
    for p in random.sample(paths, 60):
        W, H, blocks = load_problem(p)
        for tp in (float("inf"), 400):
            s = GameState(blocks, W, H, transporter=tp, temp_retrieve=True, ti_enabled=True)
            for _ in range(3):
                kids = s.get_possible_moves()
                gen = set()
                for k in kids:
                    if k.move_type == "TR":
                        gone = {_sig(b) for b in s.blocks} - {_sig(b) for b in k.blocks}
                        gen |= gone
                ours = {_sig(s.blocks[i]) for i in s.movable_block_indices()
                        if not s.blocks[i].is_target and _reaches_exit(s, i)}
                assert gen == ours, f"{p} tp={tp}: generated {len(gen)} vs judged {len(ours)}"
                checked += 1
                moves = [k for k in kids if k.move_type == "Move"]
                if not moves:
                    break
                s = random.choice(moves)
    assert checked >= 300, checked


def test_step1_matches_solver_precheck():
    """Stage 1 equals SearchSolver._is_physically_possible (all 10x10 YOR0.7 dev instances, TP 400)."""
    for p in glob.glob(os.path.join(ROOT, "instances", "dev", "10X10", "YOR0.7", "problem_*", "problem_*.txt")):
        W, H, blocks = load_problem(p)
        assert relaxed_ok(blocks, W, H, 400) == SearchSolver(W, H)._is_physically_possible(blocks, 400), p


def test_handmade_cases():
    T = lambda x, y, w=1, h=2: Block(x, y, w, h, is_target=True, weight=1)
    O = lambda x, y, w, h, wt=100: Block(x, y, w, h, weight=wt)
    # (a) unmovable walls block the whole exit column -> infeasible by relaxation
    a = [T(0, 0)] + [O(4, y, 1, 1, 900) for y in range(5)]
    assert classify(a, 5, 5, 400)[0] == "infeasible_step1"
    # (b) one movable block in front -> feasible by peeling
    b = [T(0, 0, 2, 1), O(3, 0, 2, 1)]
    assert classify(b, 5, 3, 400)[0] == "feasible_peel"
    # (c) infeasible by exhaustion: 6x4 grid; rows 0 and 3 and row 2 at x=0, 2..5 are unmovable walls.
    #     Row 1: target (0,1) 1x1, obstacle (1,1) 1x2, and a width-1 corridor at (2..5,1).
    #     The 2-tall obstacle cannot enter the corridor, so it has nowhere to go and cannot leave.
    #     Removing movable blocks opens the corridor, so stage 1 passes.
    W, H = 6, 4
    c = [Block(0, 1, 1, 1, is_target=True, weight=1), O(1, 1, 1, 2, 100)]
    walls = [(x, 0) for x in range(6)] + [(x, 3) for x in range(6)] + [(x, 2) for x in range(2, 6)] + [(0, 2)]
    c += [O(x, y, 1, 1, 900) for (x, y) in walls]
    assert relaxed_ok(c, W, H, 400), "the corridor must be open in the relaxed problem"
    assert classify(c, W, H, 400)[0] == "infeasible_step2", classify(c, W, H, 400)
    # with TP infinity the walls are movable -> feasible
    assert classify(c, W, H, float("inf"))[0].startswith("feasible")


def test_monotone_in_tp():
    """Feasible at TP 400 implies feasible at TP 600 and infinity (60 random instances)."""
    random.seed(5)
    paths = sorted(glob.glob(os.path.join(ROOT, "instances", "dev", "*", "YOR0.7", "problem_*", "problem_*.txt")))
    for p in random.sample(paths, 60):
        W, H, blocks = load_problem(p)
        r400 = classify(blocks, W, H, 400)[0]
        if r400.startswith("feasible"):
            for tp in (600, float("inf")):
                assert classify(blocks, W, H, tp)[0].startswith("feasible"), (p, tp)


def run_all_tests():
    tests = [("TR condition = move generation", test_tr_condition_matches_move_generation),
             ("stage 1 = solver precheck", test_step1_matches_solver_precheck),
             ("hand-made cases", test_handmade_cases),
             ("monotone in TP", test_monotone_in_tp)]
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

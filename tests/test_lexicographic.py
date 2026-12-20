"""Tests for the move weight M, the lexicographic objective and the early-exit condition.

    python -m tests.test_lexicographic

On small random instances, exact uniform-cost search (UCS) is compared with A*:
  - A* with M = 10,000 gives the UCS lexicographic optimum (moves, then distance)
  - A* with M = 100 gives the UCS optimum of J = 100 * moves + distance
"""
import heapq
import os
import random
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp.block import Block              # noqa: E402
from psrp.game_state import GameState     # noqa: E402
from psrp.solver import SearchSolver    # noqa: E402

STATE_CAP = 60000


def ucs(blocks, W, H, key, tr=True):
    """Exact uniform-cost search minimizing key(move_count, total_distance); None if STATE_CAP is exceeded."""
    s0 = GameState(blocks, W, H, transporter=float("inf"), temp_retrieve=tr, ti_enabled=True)
    best = {s0.get_hash(): key(0, 0)}
    pq = [(key(0, 0), 0, s0)]
    tie = 0
    while pq:
        k, _, s = heapq.heappop(pq)
        if k > best.get(s.get_hash(), k):
            continue
        if s.is_solved():
            return s.move_count, s.total_distance
        if len(best) > STATE_CAP:
            return None
        for c in s.get_possible_moves():
            kc = key(c.move_count, c.total_distance)
            hc = c.get_hash()
            if kc < best.get(hc, (float("inf"),) if isinstance(kc, tuple) else float("inf")):
                best[hc] = kc
                tie += 1
                heapq.heappush(pq, (kc, tie, c))
    return "infeasible"


def random_instance(rng):
    W, H = rng.choice([(4, 3), (5, 3), (4, 4), (5, 4)])
    for _ in range(200):
        occ = set()
        tw, th = rng.choice([(1, 1), (1, 2), (2, 1)])
        tx, ty = rng.randint(0, W // 2 - 1 if W // 2 > 0 else 0), rng.randint(0, H - th)
        if tx + tw > W:
            continue
        blocks = [Block(tx, ty, tw, th, is_target=True, weight=1)]
        occ |= {(tx + c, ty + r) for r in range(th) for c in range(tw)}
        for _ in range(rng.randint(2, 6)):
            bw, bh = rng.choice([(1, 1), (1, 2), (2, 1)])
            bx, by = rng.randint(0, W - bw), rng.randint(0, H - bh)
            cells = {(bx + c, by + r) for r in range(bh) for c in range(bw)}
            if cells & occ:
                continue
            occ |= cells
            blocks.append(Block(bx, by, bw, bh, weight=100))
        s = GameState(blocks, W, H, transporter=float("inf"), temp_retrieve=True, ti_enabled=True)
        if s.is_solved():
            continue
        # discard trivial instances where the target can exit at once
        ti = s.get_target_index()
        if any(x + s.blocks[ti].w == W for x, _, _ in s._get_reachable_positions(ti)):
            continue
        return blocks, W, H
    return None


def astar(blocks, W, H, M, tr=True):
    sol = SearchSolver(W, H, M=M)
    path = sol.solve(blocks, algo="astar", transporter=float("inf"), temp_retrieve=tr, ti_enabled=True,
                     node_limit=200000)
    if not path:
        return None
    f = path[-1]
    return f.move_count, f.total_distance


def test_random_small_instances():
    rng = random.Random(20261001)
    n = checked = 0
    while checked < 120 and n < 2000:
        n += 1
        inst = random_instance(rng)
        if inst is None:
            continue
        blocks, W, H = inst
        for tr in (True, False):
            lex = ucs(blocks, W, H, key=lambda m, d: (m, d), tr=tr)
            if lex is None:
                continue
            j100 = ucs(blocks, W, H, key=lambda m, d: 100 * m + d, tr=tr)
            a_lex = astar(blocks, W, H, 10000, tr=tr)
            a_100 = astar(blocks, W, H, 100, tr=tr)
            if lex == "infeasible":
                assert a_lex is None and a_100 is None, (blocks, tr)
                continue
            assert a_lex == lex, f"M=10000: A* {a_lex} vs lexicographic optimum {lex} (tr={tr})"
            assert a_100 is not None and 100 * a_100[0] + a_100[1] == 100 * j100[0] + j100[1], \
                f"M=100: A* {a_100} vs J optimum {j100} (tr={tr})"
            checked += 1
    assert checked >= 120, checked


def test_early_exit_counterexample():
    """Long detour (108 cells) vs clearing one block: J = 203 (2 moves) for M=100, one move (108 cells) for M=10,000."""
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
    a100 = astar(blocks, W, H, 100)
    assert 100 * a100[0] + a100[1] == 203, a100
    a_lex = astar(blocks, W, H, 10000)
    assert a_lex == (1, 108), a_lex


def run_all_tests():
    tests = [("small instances: A* = exact optimum (M=10000 lexicographic, M=100 J)", test_random_small_instances),
             ("early-exit counterexample", test_early_exit_counterexample)]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            ok += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(f"Results: {ok} passed, {len(tests) - ok} failed")
    return ok == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

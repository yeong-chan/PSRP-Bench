"""Feasibility certification of a PSRP instance (temporary retrieval TR on).

classify(blocks, w, h, transporter) returns one of:

  infeasible_step1  infeasible by relaxation: even with every movable block removed, unmovable blocks
                    keep the target from reaching the exit.
  feasible_peel     feasible by peeling: after retrieving every block that can be retrieved, the target
                    can leave directly.
  feasible_search   feasible by search: the stage-2 search found a state where the target can leave.
  infeasible_step2  infeasible by exhaustion: stage-2 search exhausted all reachable states.
  unknown           undecided: stage-2 search hit the node cap.

Why stage 2 is exact (with TR on only):
  - Monotonicity: removing a non-target block only adds free cells, so the other blocks' reach, the
    transporter's accessible region (TI) and TR eligibility can only grow, and any plan of the original
    state stays valid minus the actions on the removed block. A legal TR therefore preserves feasibility.
  - Closure P(s): retrieve blocks until none can be retrieved; unique regardless of order.
  - BFS over Moves from P(s), re-applying P to each child, is complete for feasibility.

Without TR there is no monotonicity argument, so this certification is not used. The search cap is a node
count only; a time cap would make verdicts depend on machine load and break reproducibility.
The argument carries over to general yards and polyominoes (yard parameter): removing a block only adds
free cells and widens lanes, and adding gates only adds target positions, TI start cells and TR options.
"""
from collections import deque
from typing import List, Tuple

from .block import Block
from .game_state import GameState

DEFAULT_NODE_CAP = 3000


def relaxed_ok(blocks: List[Block], w: int, h: int, transporter, yard=None) -> bool:
    """Stage 1: with only unmovable blocks as walls, can the target reach the exit column (BFS)?"""
    limit = transporter if isinstance(transporter, (int, float)) else float("inf")
    t = next(b for b in blocks if b.is_target)
    if yard is not None:
        from .geometry import relaxed_exit_reachable
        walls = set()
        for b in blocks:
            if not b.is_target and b.weight > limit:
                walls |= b.cells()
        return relaxed_exit_reachable(yard, t, walls)
    wall = set()
    for b in blocks:
        if not b.is_target and b.weight > limit:
            wall.update((b.x + c, b.y + r) for r in range(b.h) for c in range(b.w))

    def free(ox, oy):
        return all((ox + c, oy + r) not in wall for r in range(t.h) for c in range(t.w))

    seen = {(t.x, t.y)}
    q = deque([(t.x, t.y)])
    while q:
        x, y = q.popleft()
        if x + t.w == w:
            return True
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx <= w - t.w and 0 <= ny <= h - t.h and (nx, ny) not in seen and free(nx, ny):
                seen.add((nx, ny))
                q.append((nx, ny))
    return False


def _reaches_exit(state: GameState, i: int) -> bool:
    """True if block i can reach an exit position avoiding other blocks (or already touches the exit)."""
    if state.yard is not None:
        return bool(state.exit_dists(i, state._get_reachable_positions(i)))
    b = state.blocks[i]
    if b.x + b.w == state.w:
        return True
    occ = set()
    for k, o in enumerate(state.blocks):
        if k != i:
            occ.update((o.x + c, o.y + r) for r in range(o.h) for c in range(o.w))

    def free(ox, oy):
        return all((ox + c, oy + r) not in occ for r in range(b.h) for c in range(b.w))

    seen = {(b.x, b.y)}
    q = deque([(b.x, b.y)])
    while q:
        x, y = q.popleft()
        if x + b.w == state.w:
            return True
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx <= state.w - b.w and 0 <= ny <= state.h - b.h and (nx, ny) not in seen and free(nx, ny):
                seen.add((nx, ny))
                q.append((nx, ny))
    return False


def peel(state: GameState) -> GameState:
    """P(s): state after retrieving non-target blocks until none can be (same TR condition as get_possible_moves)."""
    while True:
        idx = next((i for i in state.movable_block_indices()
                    if not state.blocks[i].is_target and _reaches_exit(state, i)), None)
        if idx is None:
            return state
        state = GameState([b.copy() for k, b in enumerate(state.blocks) if k != idx], state.w, state.h,
                          transporter=state.transporter, temp_retrieve=True, ti_enabled=state.ti_enabled,
                          own_blocks=True, yard=state.yard)


def target_can_exit(state: GameState) -> bool:
    if state.is_solved():
        return True
    ti = state.get_target_index()
    return ti in state.movable_block_indices() and _reaches_exit(state, ti)


def classify(blocks: List[Block], w: int, h: int, transporter, ti_enabled: bool = True,
             node_cap: int = DEFAULT_NODE_CAP, yard=None) -> Tuple[str, int]:
    """(verdict, nodes expanded in stage 2). Assumes TR on. yard: psrp.yard.Yard (None = rectangle, east exit)."""
    if not relaxed_ok(blocks, w, h, transporter, yard):
        return "infeasible_step1", 0
    s0 = peel(GameState(blocks, w, h, transporter=transporter, temp_retrieve=True, ti_enabled=ti_enabled,
                        yard=yard))
    if target_can_exit(s0):
        return "feasible_peel", 0
    seen = {s0.get_hash()}
    q = deque([s0])
    n = 0
    while q:
        if n >= node_cap:
            return "unknown", n
        s = q.popleft()
        n += 1
        for k in s.get_possible_moves():
            if k.move_type != "Move":
                continue
            c = peel(k)
            hk = c.get_hash()
            if hk in seen:
                continue
            if target_can_exit(c):
                return "feasible_search", n
            seen.add(hk)
            q.append(c)
    return "infeasible_step2", n

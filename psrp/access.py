"""Access rule (transporter interference): which blocks the transporter can reach.

access="exit": before every move, blocks touching the free space reachable from the exit cells (through empty cells)
    and blocks touching an exit cell are accessible. Depends on the layout only (implemented in
    GameState.movable_block_indices and geometry.movable_indices, not here).

access="last": the transporter starts at the exit and afterwards at the position where it last set a block down.
    - After a Move: the free space reachable from the cells around the block just placed is accessible.
    - If that region or the placed block touches an exit cell, the transporter can leave the yard, so the whole free
      space reachable from the exit cells and all blocks touching an exit cell are accessible as well.
    - At the start and after a temporary retrieval (TR) the transporter is outside the yard: same as 'exit'.
    The same layout can have different accessible blocks, so closed lists use GameState.state_key(); heuristic
    caches depend on the layout only and use get_hash().

Every plan legal under 'exit' is legal under 'last' (C*_last <= C*_exit). After a TR, last_moved_block_index is
only for display; do not call movable_from_last on a TR state (after_move filters it out).
"""
from collections import deque

ACCESS_RULES = ("exit", "last")
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_RECT_EXIT = {}


def check_rule(access: str) -> str:
    if access not in ACCESS_RULES:
        raise ValueError(f"access must be one of {ACCESS_RULES}: {access!r}")
    return access


def after_move(state) -> bool:
    """True if the state starts from the last placement: after a Move, with the payload and TI filters on."""
    return (state.access == "last" and state.move_type == "Move" and state.last_moved_block_index is not None
            and state.transporter is not False and state.ti_enabled)


def rect_exit_cells(w: int, h: int) -> frozenset:
    """Exit cells (right column) of a rectangular yard."""
    k = (w, h)
    if k not in _RECT_EXIT:
        _RECT_EXIT[k] = frozenset((w - 1, y) for y in range(h))
    return _RECT_EXIT[k]


def movable_from_last(state, inside, exit_cells) -> list:
    """Indices of movable blocks under the last rule after a Move. inside(cell): usable cell; exit_cells: exit cells."""
    limit = state.transporter if isinstance(state.transporter, (int, float)) else float("inf")
    cells = [b.cells() for b in state.blocks]
    occ = set().union(*cells)
    connected = set()

    def flood(seeds):
        q = deque()
        for c in seeds:
            if c not in connected and c not in occ and inside(c):
                connected.add(c)
                q.append(c)
        while q:
            x, y = q.popleft()
            for dx, dy in STEPS:
                n = (x + dx, y + dy)
                if n not in connected and n not in occ and inside(n):
                    connected.add(n)
                    q.append(n)

    moved = cells[state.last_moved_block_index]
    flood([(x + dx, y + dy) for (x, y) in moved for dx, dy in STEPS])
    outside = not moved.isdisjoint(exit_cells) or not connected.isdisjoint(exit_cells)
    if outside:
        flood(exit_cells)
    out = []
    for i, b in enumerate(state.blocks):
        if b.weight > limit:
            continue
        c = cells[i]
        if outside and not c.isdisjoint(exit_cells):
            out.append(i)
        elif any((x + dx, y + dy) in connected for (x, y) in c for dx, dy in STEPS):
            out.append(i)
    return out

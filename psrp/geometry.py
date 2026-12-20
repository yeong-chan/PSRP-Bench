"""General-yard code path of GameState, used when state.yard is set.

Mirrors the rectangular code in game_state.py (same order, same values; Yard.rect(W, H) must give identical results).
Differences: footprint = Block.offsets(); inside test = Yard.inside (blocked cells excluded); exit test =
Yard.exit_table (touching the gate and a free lane); TI starts from all gate cells.
"""
from collections import deque

from .block import shape_key

STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))     # same direction order as _get_reachable_positions and slide_path
INF = float("inf")


def occupied_except(state, idx):
    occ = set()
    for i, b in enumerate(state.blocks):
        if i != idx:
            occ.update(b.cells())
    return occ


def exit_ok(yard, offs, x, y, occ) -> bool:
    """True if footprint offs at origin (x, y) is an exit origin of some gate and its lane is disjoint from occ."""
    opts = yard.exit_table(offs).get((x, y))
    return opts is not None and any(occ.isdisjoint(lane) for _, lane in opts)


def is_exit_at(state, idx, x, y) -> bool:
    return exit_ok(state.yard, state.blocks[idx].offsets(), x, y, occupied_except(state, idx))


def is_solved(state) -> bool:
    ti = state.get_target_index()
    if ti < 0:
        return False
    t = state.blocks[ti]
    return exit_ok(state.yard, t.offsets(), t.x, t.y, occupied_except(state, ti))


def _free_fn(yard, offs, occ):
    inside = yard.inside

    def free(ox, oy):
        for a, b in offs:
            c = (ox + a, oy + b)
            if c in occ or not inside(c):
                return False
        return True
    return free


def reachable_positions(state, idx):
    """General version of GameState._get_reachable_positions (same SPFA, same visit order)."""
    block = state.blocks[idx]
    free = _free_fn(state.yard, block.offsets(), occupied_except(state, idx))
    span = max(state.w, state.h)
    queue = deque([(block.x, block.y, 0)])
    visited = {(block.x, block.y): 0}
    while queue:
        cx, cy, dist = queue.popleft()
        for dx, dy in STEPS:
            for step in range(1, span):
                nx, ny = cx + dx * step, cy + dy * step
                if not free(nx, ny):
                    break
                new_dist = dist + step
                if visited.get((nx, ny), INF) > new_dist:
                    visited[(nx, ny)] = new_dist
                    queue.append((nx, ny, new_dist))
    return [(x, y, d) for (x, y), d in visited.items() if (x, y) != (block.x, block.y)]


def movable_indices(state):
    """General version of GameState.movable_block_indices."""
    n = len(state.blocks)
    if state.transporter is False:
        return list(range(n))
    limit = state.transporter if isinstance(state.transporter, (int, float)) else INF
    if not state.ti_enabled:
        return [i for i, b in enumerate(state.blocks) if b.weight <= limit]
    yard = state.yard
    block_cells = set()
    for b in state.blocks:
        block_cells |= b.cells()
    connected = set()
    queue = deque()
    for c in sorted(yard.gate_cells):
        if c not in block_cells:
            connected.add(c)
            queue.append(c)
    while queue:
        qx, qy = queue.popleft()
        for dx, dy in STEPS:
            c = (qx + dx, qy + dy)
            if c not in connected and c not in block_cells and yard.inside(c):
                connected.add(c)
                queue.append(c)
    out = []
    for i, b in enumerate(state.blocks):
        if b.weight > limit:
            continue
        cells = b.cells()
        if not cells.isdisjoint(yard.gate_cells):
            out.append(i)
            continue
        if any((x + dx, y + dy) in connected for (x, y) in cells for dx, dy in STEPS):
            out.append(i)
    return out


def exit_items(state, idx, reach):
    """Entries (x, y, d) of reach at which block idx touches an exit (order kept)."""
    b = state.blocks[idx]
    offs, occ, yard = b.offsets(), occupied_except(state, idx), state.yard
    return [it for it in reach if exit_ok(yard, offs, it[0], it[1], occ)]


def exit_dists(state, idx, reach):
    """Distances of exit_items, plus 0 if the block already touches an exit."""
    out = [d for _, _, d in exit_items(state, idx, reach)]
    b = state.blocks[idx]
    if is_exit_at(state, idx, b.x, b.y):
        out.append(0)
    return out


def possible_moves(state):
    """General version of GameState.get_possible_moves (same order: Moves per block, then TR)."""
    cls = state.__class__
    nxt = []
    # movable_block_indices handles both access rules
    for i in state.movable_block_indices():
        reach = reachable_positions(state, i)
        ob = state.blocks[i]
        for nx, ny, dist in reach:
            nb = list(state.blocks)          # copy only the moved block; share the rest with the parent
            nb[i] = type(ob)(nx, ny, ob.w, ob.h, ob.is_target, ob.weight, ob.shape)
            nxt.append(cls(nb, state.w, state.h, state.move_count + 1, state.total_distance + dist, state,
                           state.transporter, i, state.temp_retrieve, ti_enabled=state.ti_enabled,
                           move_type="Move", own_blocks=True, yard=state.yard, access=state.access))
        if state.temp_retrieve and not state.blocks[i].is_target:
            exits = exit_dists(state, i, reach)
            if exits:
                nb = [b for k, b in enumerate(state.blocks) if k != i]
                nxt.append(cls(nb, state.w, state.h, state.move_count + 2, state.total_distance + min(exits), state,
                               state.transporter, i, state.temp_retrieve, ti_enabled=state.ti_enabled,
                               move_type="TR", own_blocks=True, yard=state.yard, access=state.access))
    return nxt


def state_hash(state) -> str:
    """General version of get_hash; polyominoes append their shape mask."""
    sigs = sorted(f"{b.x},{b.y},{b.is_target},{b.w},{b.h},{b.weight}"
                  + ("" if b.shape is None else f",{shape_key(b.w, b.shape)}") for b in state.blocks)
    return "|".join(sigs)


def slide_path(state, idx, goal_xy):
    """General version of game_state.slide_path."""
    block = state.blocks[idx]
    free = _free_fn(state.yard, block.offsets(), occupied_except(state, idx))
    span = max(state.w, state.h)
    start = (block.x, block.y)
    queue = deque([(block.x, block.y, 0)])
    visited = {start: 0}
    prev = {start: None}
    while queue:
        cx, cy, dist = queue.popleft()
        if visited.get((cx, cy), INF) < dist:
            continue
        for dx, dy in STEPS:
            for step in range(1, span):
                nx, ny = cx + dx * step, cy + dy * step
                if not free(nx, ny):
                    break
                new_dist = dist + step
                if visited.get((nx, ny), INF) > new_dist:
                    visited[(nx, ny)] = new_dist
                    prev[(nx, ny)] = (cx, cy)
                    queue.append((nx, ny, new_dist))
    if goal_xy not in prev:
        return []
    path, cur = [], goal_xy
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return path[::-1]


def relaxed_exit_reachable(yard, target, wall_cells) -> bool:
    """BFS of the target origin with only wall cells (unmovable blocks) as obstacles: can it reach an exit origin
    whose lane has no wall? General version of feasibility.relaxed_ok."""
    offs = target.offsets()
    tab = yard.exit_table(offs)
    free = _free_fn(yard, offs, wall_cells)
    start = (target.x, target.y)
    seen, q = {start}, deque([start])
    while q:
        x, y = q.popleft()
        opts = tab.get((x, y))
        if opts is not None and any(wall_cells.isdisjoint(lane) for _, lane in opts):
            return True
        for dx, dy in STEPS:
            n = (x + dx, y + dy)
            if n not in seen and free(*n):
                seen.add(n)
                q.append(n)
    return False

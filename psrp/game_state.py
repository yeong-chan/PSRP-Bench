"""GameState: a block layout of the yard. get_possible_moves() generates the successor states."""
from array import array
from collections import deque
from typing import List, Optional, Tuple
from .block import Block
from . import access as _acc
from . import geometry as _geo

# block type ids used by place_key: (w, h, is_target, weight, shape) -> 0, 1, 2, ...
_TYPE_IDS = {}


def _packed(blocks):
    """Per block (type id << 16) | (x << 8) | y; None if out of range (place_key then falls back to get_hash)."""
    out = []
    for b in blocks:
        k = (b.w, b.h, b.is_target, b.weight, b.shape)
        t = _TYPE_IDS.get(k)
        if t is None:
            t = _TYPE_IDS[k] = len(_TYPE_IDS)
        if t > 0xFFFF or not (0 <= b.x < 256 and 0 <= b.y < 256):
            return None
        out.append((t << 16) | (b.x << 8) | b.y)
    return out


class GameState:
    def __init__(
        self,
        blocks: List[Block],
        w: int,
        h: int,
        moves: int = 0,
        dist: int = 0,
        parent: Optional["GameState"] = None,
        transporter=False,
        last_moved: Optional[int] = None,
        temp_retrieve: bool = False,
        ti_enabled: bool = True,
        h_val: float = 0,
        g_val: float = 0,
        move_type: str = "Move",
        own_blocks: bool = False,
        yard=None,
        access: str = "exit",
    ):
        # own_blocks=True: the caller just built this list and hands over ownership, so skip the copy
        self.blocks = blocks if own_blocks else [b.copy() for b in blocks]
        self.w, self.h = w, h
        self.move_count = moves
        self.total_distance = dist
        self.parent = parent
        self.transporter = transporter
        self.last_moved_block_index = last_moved
        self.temp_retrieve = temp_retrieve
        self.ti_enabled = ti_enabled
        # None = rectangular yard with an east exit; a psrp.yard.Yard selects the general path in geometry.py
        self.yard = yard
        # access rule (access.py): "exit" = BFS from the exit before every move, "last" = BFS from the last placement
        self.access = access if access == "exit" else _acc.check_rule(access)

        self.h_val = h_val
        self.g_val = g_val
        self.move_type = move_type

        self._hash = None
        self._pkey = None       # place_key (compact internal key)
        self._amask = None      # access_mask (last rule)
        self._movable = None    # movable blocks under the last rule (states after a Move only)

    # --- state queries ---
    def get_hash(self) -> str:
        if self._hash is None:
            if self.yard is not None:
                self._hash = _geo.state_hash(self)
            else:
                block_sigs = sorted(
                    f"{b.x},{b.y},{b.is_target},{b.w},{b.h},{b.weight}"
                    for b in self.blocks
                )
                self._hash = "|".join(block_sigs)
        return self._hash

    def place_key(self):
        """Compact key with the same equivalence classes as get_hash() (layout up to block order): sorted 4-byte
        codes per block. Falls back to the get_hash() string if type ids or coordinates overflow."""
        if self._pkey is None:
            vals = _packed(self.blocks)
            if vals is None:
                self._pkey = self.get_hash()
            else:
                vals.sort()
                self._pkey = array("I", vals).tobytes()
        return self._pkey

    def access_mask(self) -> int:
        """Bitmask of movable blocks; bit = rank of the block in place_key order. Compare only within one layout."""
        if self._amask is None:
            vals = _packed(self.blocks)
            if vals is None:
                vals = [f"{b.x},{b.y},{b.is_target},{b.w},{b.h},{b.weight},{b.shape}" for b in self.blocks]
            rank = {v: r for r, v in enumerate(sorted(vals))}
            m = 0
            for i in self.movable_block_indices():
                m |= 1 << rank[vals[i]]
            self._amask = m
        return self._amask

    def state_key(self):
        """Key for duplicate detection: get_hash() under 'exit'; (place_key, access_mask) under 'last', where the
        accessible blocks depend on the previous move. Heuristic caches depend on the layout only (place_key)."""
        if self.access == "exit":
            return self.get_hash()
        return (self.place_key(), self.access_mask())

    def is_solved(self) -> bool:
        if self.yard is not None:
            return _geo.is_solved(self)
        return any(b.is_target and b.x + b.w == self.w for b in self.blocks)

    def __lt__(self, other):
        if self.move_count != other.move_count:
            return self.move_count < other.move_count
        return self.total_distance < other.total_distance

    # --- reachable positions ---
    def _get_reachable_positions(self, idx: int) -> List[Tuple[int, int, int]]:
        """All positions block idx can reach by multi-leg travel: [(new_x, new_y, travel_distance), ...]."""
        if self.yard is not None:
            return _geo.reachable_positions(self, idx)
        block = self.blocks[idx]
        occupied = set()
        for i, b in enumerate(self.blocks):
            if i == idx:
                continue
            for r in range(b.h):
                for c in range(b.w):
                    occupied.add((b.x + c, b.y + r))

        queue = deque([(block.x, block.y, 0)])
        visited = {(block.x, block.y): 0}

        while queue:
            cx, cy, dist = queue.popleft()
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                for step in range(1, max(self.w, self.h)):
                    nx, ny = cx + dx * step, cy + dy * step
                    if not (0 <= nx <= self.w - block.w and 0 <= ny <= self.h - block.h):
                        break
                    is_collided = False
                    for r in range(block.h):
                        for c in range(block.w):
                            if (nx + c, ny + r) in occupied:
                                is_collided = True
                                break
                        if is_collided:
                            break
                    if is_collided:
                        break
                    new_dist = dist + step
                    if visited.get((nx, ny), float("inf")) > new_dist:
                        visited[(nx, ny)] = new_dist
                        queue.append((nx, ny, new_dist))

        reachable = []
        for (x, y), d in visited.items():
            if (x, y) != (block.x, block.y):
                reachable.append((x, y, d))
        return reachable

    # --- legal actions ---
    def movable_block_indices(self) -> List[int]:
        """Indices of blocks the transporter can move now (target included).

        Applies the payload limit (weight <= transporter) and, with TI on, the access rule: the block touches the
        exit column or the free space reachable from the exit column. transporter=False allows every block.
        Under access="last" after a Move, BFS starts from the last placement (access.py).
        """
        if _acc.after_move(self):
            if self._movable is None:
                if self.yard is not None:
                    self._movable = _acc.movable_from_last(self, self.yard.inside, self.yard.gate_cells)
                else:
                    w, h = self.w, self.h
                    self._movable = _acc.movable_from_last(
                        self, lambda c: 0 <= c[0] < w and 0 <= c[1] < h, _acc.rect_exit_cells(w, h))
            return list(self._movable)
        if self.yard is not None:
            return _geo.movable_indices(self)
        movable_indices = list(range(len(self.blocks)))

        # payload limit plus optional access filter
        if self.transporter is not False:
            limit = (
                self.transporter
                if isinstance(self.transporter, (int, float))
                else float("inf")
            )

            if self.ti_enabled:
                # TI on: BFS over free space from the exit; only touching blocks are movable
                block_cells = set()
                for b in self.blocks:
                    for r in range(b.h):
                        for c in range(b.w):
                            block_cells.add((b.x + c, b.y + r))

                connected_free = set()
                queue = deque()
                for r in range(self.h):
                    if (self.w - 1, r) not in block_cells:
                        queue.append((self.w - 1, r))
                        connected_free.add((self.w - 1, r))
                while queue:
                    qx, qy = queue.popleft()
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = qx + dx, qy + dy
                        if (
                            0 <= nx < self.w
                            and 0 <= ny < self.h
                            and (nx, ny) not in block_cells
                            and (nx, ny) not in connected_free
                        ):
                            connected_free.add((nx, ny))
                            queue.append((nx, ny))

                movable_indices = []
                for i, b in enumerate(self.blocks):
                    if b.weight > limit:
                        continue
                    if b.x + b.w == self.w:
                        movable_indices.append(i)
                        continue
                    check_pts = []
                    for x in range(b.x, b.x + b.w):
                        check_pts.extend([(x, b.y - 1), (x, b.y + b.h)])
                    for y in range(b.y, b.y + b.h):
                        check_pts.extend([(b.x - 1, y), (b.x + b.w, y)])
                    if any(pt in connected_free for pt in check_pts):
                        movable_indices.append(i)
            else:
                # TI off: payload limit only
                movable_indices = [
                    i for i, b in enumerate(self.blocks)
                    if b.weight <= limit
                ]

        return movable_indices

    def get_possible_moves(self) -> List["GameState"]:
        if self.yard is not None:
            return _geo.possible_moves(self)
        next_states = []
        movable_indices = self.movable_block_indices()

        # successors for each movable block
        for i in movable_indices:
            reachable = self._get_reachable_positions(i)

            # 1. relocation within the yard: only the moved block is new; the rest is shared with the parent
            ob = self.blocks[i]
            for nx, ny, dist in reachable:
                nb = list(self.blocks)
                nb[i] = Block(nx, ny, ob.w, ob.h, ob.is_target, ob.weight, ob.shape)
                next_states.append(
                    GameState(
                        nb,
                        self.w,
                        self.h,
                        self.move_count + 1,
                        self.total_distance + dist,
                        self,
                        self.transporter,
                        i,
                        self.temp_retrieve,
                        ti_enabled=self.ti_enabled,
                        move_type="Move",
                        own_blocks=True,   # nb is a fresh list
                        access=self.access,
                    )
                )

            # 2. temporary retrieval (TR)
            if self.temp_retrieve and not self.blocks[i].is_target:
                exits = [
                    d
                    for nx, ny, d in reachable
                    if nx + self.blocks[i].w == self.w
                ]
                # a block already at the exit can be retrieved at distance 0
                if self.blocks[i].x + self.blocks[i].w == self.w:
                    exits.append(0)
                if exits:
                    retrieved_blocks = [
                        b for k, b in enumerate(self.blocks) if k != i
                    ]
                    next_states.append(
                        GameState(
                            retrieved_blocks,
                            self.w,
                            self.h,
                            self.move_count + 2,
                            self.total_distance + min(exits),
                            self,
                            self.transporter,
                            i,
                            self.temp_retrieve,
                            ti_enabled=self.ti_enabled,
                            move_type="TR",
                            own_blocks=True,   # retrieved_blocks is a fresh list
                            access=self.access,
                        )
                    )

        return next_states

    # --- utilities ---
    def get_occupied_cells(self) -> set:
        """Set of cells occupied by any block."""
        cells = set()
        for b in self.blocks:
            cells.update(b.cells())
        return cells

    def get_target_block(self) -> Optional[Block]:
        return next((b for b in self.blocks if b.is_target), None)

    def get_target_index(self) -> int:
        return next((i for i, b in enumerate(self.blocks) if b.is_target), -1)

    def exit_dists(self, idx: int, reach) -> List[int]:
        """Distances of positions in reach (from _get_reachable_positions) where block idx touches the exit, plus 0
        if it already does."""
        if self.yard is not None:
            return _geo.exit_dists(self, idx, reach)
        b = self.blocks[idx]
        out = [d for x, y, d in reach if x + b.w == self.w]
        if b.x + b.w == self.w:
            out.append(0)
        return out

    def exit_items(self, idx: int, reach) -> list:
        """Entries (x, y, d) of reach where block idx touches the exit (current position excluded, order kept)."""
        if self.yard is not None:
            return _geo.exit_items(self, idx, reach)
        w = self.blocks[idx].w
        return [it for it in reach if it[0] + w == self.w]

    def is_exit_at(self, idx: int, x: int, y: int) -> bool:
        """True if block idx placed at (x, y) touches the exit (other blocks stay)."""
        if self.yard is not None:
            return _geo.is_exit_at(self, idx, x, y)
        return x + self.blocks[idx].w == self.w

    def copy_without_parent(self) -> "GameState":
        """Copy without the parent reference."""
        gs = GameState(
            self.blocks,
            self.w,
            self.h,
            self.move_count,
            self.total_distance,
            parent=None,
            transporter=self.transporter,
            last_moved=self.last_moved_block_index,
            temp_retrieve=self.temp_retrieve,
            ti_enabled=self.ti_enabled,
            h_val=self.h_val,
            g_val=self.g_val,
            move_type=self.move_type,
            yard=self.yard,
            access=self.access,
        )
        return gs


def stable_block_ids(path):
    """Block ids that stay fixed along a solution path: {(w, h, round(weight, 2)): id}.

    List indices shift when TR deletes a block, so ids are keyed by the move-invariant (w, h, weight).
    """
    ids, nxt = {}, 1
    for st in path:
        for b in st.blocks:
            if b.is_target:
                continue
            key = (b.w, b.h, round(b.weight, 2))
            if key not in ids:
                ids[key] = nxt
                nxt += 1
    return ids


def slide_path(state, idx, goal_xy):
    """Corner points [(x0, y0), (x1, y1), ...] (block top-left) of a shortest rectilinear path of block idx to goal_xy.

    Follows the same movement rule as _get_reachable_positions and records predecessors. Returns [] if unreachable.
    """
    if state.yard is not None:
        return _geo.slide_path(state, idx, goal_xy)
    from collections import deque

    block = state.blocks[idx]
    occupied = set()
    for i, b in enumerate(state.blocks):
        if i == idx:
            continue
        for r in range(b.h):
            for c in range(b.w):
                occupied.add((b.x + c, b.y + r))

    start = (block.x, block.y)
    queue = deque([(block.x, block.y, 0)])
    visited = {start: 0}
    prev = {start: None}

    while queue:
        cx, cy, dist = queue.popleft()
        if visited.get((cx, cy), float("inf")) < dist:
            continue
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            for step in range(1, max(state.w, state.h)):
                nx, ny = cx + dx * step, cy + dy * step
                if not (0 <= nx <= state.w - block.w and 0 <= ny <= state.h - block.h):
                    break
                is_collided = False
                for r in range(block.h):
                    for c in range(block.w):
                        if (nx + c, ny + r) in occupied:
                            is_collided = True
                            break
                    if is_collided:
                        break
                if is_collided:
                    break
                new_dist = dist + step
                if visited.get((nx, ny), float("inf")) > new_dist:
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

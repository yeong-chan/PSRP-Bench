"""Yard shape (experimental): usable cells (W x H minus blocked cells) and gates (straight lines of boundary cells with an outward direction).

If GameState.yard is None the rectangular yard with an east exit is used. Yard.rect(W, H) must give the same values.

Exit origin (exit_table): a position of footprint F at origin o from which it can be pushed straight out through
gate g: (1) all footprint cells usable, (2) at least one cell in g, (3) going straight outward from every footprint
cell leaves the yard last through a cell of g. The lane is the set of usable cells outside the footprint on those
lines; another block in the lane means the exit is not reached. For rectangles the lane is always empty (x + w == W).
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Optional, Sequence, Tuple

Cell = Tuple[int, int]
DIRS = {"E": (1, 0), "W": (-1, 0), "S": (0, 1), "N": (0, -1)}
_STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class Gate:
    """One gate. d: outward direction; cells: usable cells whose neighbor in that direction is outside (one straight run)."""
    name: str
    d: str
    cells: FrozenSet[Cell]


class Yard:
    def __init__(self, w: int, h: int, blocked: Iterable[Cell] = (), gates: Optional[Sequence[Gate]] = None):
        self.w, self.h = int(w), int(h)
        self.blocked = frozenset(blocked)
        if gates is None:
            gates = (Gate("E", "E", frozenset((self.w - 1, y) for y in range(self.h))),)
        self.gates = tuple(gates)
        self.gate_cells = frozenset().union(*(g.cells for g in self.gates))
        self._exit_cache: Dict[tuple, dict] = {}
        self._odist_cache: Dict[tuple, dict] = {}
        self._gdist_cache: Dict[int, dict] = {}
        self._validate()

    @classmethod
    def rect(cls, w: int, h: int) -> "Yard":
        """Rectangular yard whose whole east side is the exit."""
        return cls(w, h)

    def is_default_rect(self) -> bool:
        return not self.blocked and len(self.gates) == 1 and self.gates[0].d == "E" \
            and self.gates[0].cells == frozenset((self.w - 1, y) for y in range(self.h))

    def inside(self, c: Cell) -> bool:
        x, y = c
        return 0 <= x < self.w and 0 <= y < self.h and c not in self.blocked

    def fits(self, offs, ox: int, oy: int) -> bool:
        return all(self.inside((ox + a, oy + b)) for a, b in offs)

    def n_cells(self) -> int:
        return self.w * self.h - len(self.blocked)

    def _validate(self):
        for (x, y) in self.blocked:
            if not (0 <= x < self.w and 0 <= y < self.h):
                raise ValueError(f"blocked cell {(x, y)} is outside the {self.w}x{self.h} bounding box")
        names = [g.name for g in self.gates]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate gate names: {names}")
        for g in self.gates:
            if g.d not in DIRS or not g.cells:
                raise ValueError(f"gate {g.name}: bad direction {g.d!r} or empty cell list")
            dx, dy = DIRS[g.d]
            for (x, y) in g.cells:
                if not self.inside((x, y)) or self.inside((x + dx, y + dy)):
                    raise ValueError(f"gate {g.name}: {(x, y)} is not a usable cell whose {g.d} neighbor is outside the yard")
            axis_vals = {x for x, _ in g.cells} if g.d in ("E", "W") else {y for _, y in g.cells}
            if len(axis_vals) != 1:
                raise ValueError(f"gate {g.name}: cells are not on one line")
            run = sorted(y for _, y in g.cells) if g.d in ("E", "W") else sorted(x for x, _ in g.cells)
            if run != list(range(run[0], run[0] + len(run))):
                raise ValueError(f"gate {g.name}: cells are not contiguous")

    def exit_table(self, offs) -> Dict[Cell, Tuple[Tuple[int, FrozenSet[Cell]], ...]]:
        """Exit origins of footprint offs: origin -> ((gate index, lane cells), ...). Cached per shape."""
        offs = tuple(offs)
        tab = self._exit_cache.get(offs)
        if tab is not None:
            return tab
        tab = {}
        maxa = max(a for a, _ in offs)
        maxb = max(b for _, b in offs)
        for oy in range(self.h - maxb):
            for ox in range(self.w - maxa):
                if not self.fits(offs, ox, oy):
                    continue
                foot = {(ox + a, oy + b) for a, b in offs}
                opts = []
                for gi, g in enumerate(self.gates):
                    if foot.isdisjoint(g.cells):
                        continue
                    dx, dy = DIRS[g.d]
                    lane, ok = set(), True
                    for (x, y) in foot:
                        while True:
                            nx, ny = x + dx, y + dy
                            if not self.inside((nx, ny)):
                                ok = (x, y) in g.cells
                                break
                            if (nx, ny) not in foot:
                                lane.add((nx, ny))
                            x, y = nx, ny
                        if not ok:
                            break
                    if ok:
                        opts.append((gi, frozenset(lane)))
                if opts:
                    tab[(ox, oy)] = tuple(opts)
        self._exit_cache[offs] = tab
        return tab

    def origin_dist(self, offs) -> Dict[Cell, int]:
        """Per origin of footprint offs, minimum unit steps to an exit origin in an empty yard (lane ignored); unreachable origins are absent."""
        offs = tuple(offs)
        d = self._odist_cache.get(offs)
        if d is not None:
            return d
        d = {o: 0 for o in self.exit_table(offs)}
        q = deque(sorted(d))
        while q:
            x, y = q.popleft()
            for dx, dy in _STEPS:
                n = (x + dx, y + dy)
                if n not in d and self.fits(offs, *n):
                    d[n] = d[(x, y)] + 1
                    q.append(n)
        self._odist_cache[offs] = d
        return d

    def cell_dist_to_gate(self, gi: int) -> Dict[Cell, int]:
        """Usable cell -> 4-neighbor distance to a cell of gate gi (blocks ignored); used for MBP-R tie-breaking."""
        d = self._gdist_cache.get(gi)
        if d is not None:
            return d
        d = {c: 0 for c in self.gates[gi].cells}
        q = deque(sorted(d))
        while q:
            x, y = q.popleft()
            for dx, dy in _STEPS:
                n = (x + dx, y + dy)
                if n not in d and self.inside(n):
                    d[n] = d[(x, y)] + 1
                    q.append(n)
        self._gdist_cache[gi] = d
        return d

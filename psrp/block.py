"""Block data class.

shape: cell offsets of a polyomino block (relative to the bounding-box origin, row-major tuple).
None means a w x h rectangle. Blocks are never rotated.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

Offsets = Tuple[Tuple[int, int], ...]


@lru_cache(maxsize=None)
def rect_offsets(w: int, h: int) -> Offsets:
    """Cell offsets of a w x h rectangle, row-major."""
    return tuple((c, r) for r in range(h) for c in range(w))


def make_shape(cells) -> Tuple[int, int, Offsets]:
    """Cells -> (w, h, normalized offsets), shifted to the origin and row-major sorted. ValueError unless 4-connected."""
    cells = set(cells)
    if not cells:
        raise ValueError("empty shape")
    x0 = min(x for x, _ in cells)
    y0 = min(y for _, y in cells)
    offs = tuple(sorted(((x - x0, y - y0) for x, y in cells), key=lambda c: (c[1], c[0])))
    s = set(offs)
    seen, stack = {offs[0]}, [offs[0]]
    while stack:
        a, b = stack.pop()
        for n in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if n in s and n not in seen:
                seen.add(n)
                stack.append(n)
    if len(seen) != len(s):
        raise ValueError(f"shape is not 4-connected: {offs}")
    return max(a for a, _ in offs) + 1, max(b for _, b in offs) + 1, offs


def shape_key(w: int, shape: Offsets) -> int:
    """Row-major bitmask of a shape (width w), used in hashes and display."""
    return sum(1 << (b * w + a) for a, b in shape)


@dataclass(slots=True)
class Block:
    # slots save memory. Blocks inside a state are never mutated: a successor copies only the moved block.
    x: int
    y: int
    w: int
    h: int
    is_target: bool = False
    weight: float = 0.0
    shape: Optional[Offsets] = None

    def copy(self):
        return Block(self.x, self.y, self.w, self.h, self.is_target, self.weight, self.shape)

    @property
    def area(self):
        return self.w * self.h if self.shape is None else len(self.shape)

    @property
    def right_edge(self):
        """x coordinate of the right edge of the bounding box (x + w)."""
        return self.x + self.w

    @property
    def bottom_edge(self):
        return self.y + self.h

    def offsets(self) -> Offsets:
        """Cell offsets (rect_offsets for a rectangle)."""
        return rect_offsets(self.w, self.h) if self.shape is None else self.shape

    def cells(self):
        """Set of all (x, y) cells the block occupies."""
        return {(self.x + a, self.y + b) for a, b in self.offsets()}

    def __repr__(self):
        t = "T" if self.is_target else "B"
        s = "" if self.shape is None else f",s={shape_key(self.w, self.shape)}"
        return f"{t}({self.x},{self.y},{self.w}x{self.h},w={self.weight:.0f}{s})"

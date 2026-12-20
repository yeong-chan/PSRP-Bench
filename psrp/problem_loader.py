"""Instance file reader and writer.

Basic format: line 1 `W H 1`, then `x y w h weight` per block (the first block is the target).
Extended format: `@blocked x0 y0 x1 y1` and `@gate NAME DIR x0 y0 x1 y1` lines (inclusive rectangles) and a 6th block
field (row-major shape bit string). Read it with load_instance only; load_problem raises on it.
"""
import os
from typing import List, Tuple
from .block import Block, make_shape


def _parse(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    gw, gh, _ = map(int, lines[0].split())
    blocks, blocked, gates, extended = [], set(), [], False
    for i, line in enumerate(lines[1:]):
        if line.startswith("@"):
            extended = True
            tok = line.split()
            if tok[0] == "@blocked" and len(tok) == 5:
                x0, y0, x1, y1 = map(int, tok[1:])
                blocked |= {(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)}
            elif tok[0] == "@gate" and len(tok) == 7:
                x0, y0, x1, y1 = map(int, tok[3:])
                gates.append((tok[1], tok[2],
                              frozenset((x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1))))
            else:
                raise ValueError(f"Invalid yard line at line {i + 2}: {line}")
            continue
        vals = line.split()
        if len(vals) not in (5, 6):
            raise ValueError(f"Invalid block at line {i + 2}")
        x, y, w, h = map(int, vals[:4])
        shape = None
        if len(vals) == 6:
            extended = True
            bits = vals[5]
            if len(bits) != w * h or set(bits) - {"0", "1"}:
                raise ValueError(f"Invalid shape at line {i + 2}")
            sw, sh, offs = make_shape((k % w, k // w) for k, ch in enumerate(bits) if ch == "1")
            if (sw, sh) != (w, h):
                raise ValueError(f"Shape bounding box != {w}x{h} at line {i + 2}")
            shape = None if len(offs) == w * h else offs
        blocks.append(Block(x, y, w, h, is_target=(len(blocks) == 0), weight=float(vals[4]), shape=shape))
    return gw, gh, blocks, blocked, gates, extended


def load_problem(path: str) -> Tuple[int, int, List[Block]]:
    gw, gh, blocks, _, _, extended = _parse(path)
    if extended:
        raise ValueError(f"{path}: general yard / polyomino format; use psrp.problem_loader.load_instance")
    return gw, gh, blocks


def load_instance(path: str):
    """(gw, gh, blocks, yard); yard is None for the basic format."""
    from .yard import Gate, Yard
    gw, gh, blocks, blocked, gates, extended = _parse(path)
    if not extended:
        return gw, gh, blocks, None
    gs = [Gate(n, d, c) for n, d, c in gates] or None
    return gw, gh, blocks, Yard(gw, gh, blocked, gs)


def _runs(cells):
    """Cells -> per-row runs [(x0, y, x1, y)] in deterministic order."""
    out = []
    for y in sorted({c[1] for c in cells}):
        xs = sorted(x for x, yy in cells if yy == y)
        s = p = xs[0]
        for x in xs[1:]:
            if x != p + 1:
                out.append((s, y, p, y))
                s = x
            p = x
        out.append((s, y, p, y))
    return out


def save_instance(path: str, gw: int, gh: int, blocks: List[Block], yard=None):
    """Without a yard or shapes the output is byte-identical to save_problem."""
    if yard is None and all(b.shape is None for b in blocks):
        save_problem(path, gw, gh, blocks)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blocks_sorted = sorted(blocks, key=lambda b: not b.is_target)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{gw} {gh} 1\n")
        if yard is not None:
            for x0, y0, x1, y1 in (_runs(yard.blocked) if yard.blocked else []):
                f.write(f"@blocked {x0} {y0} {x1} {y1}\n")
            for g in yard.gates:
                xs = [x for x, _ in g.cells]
                ys = [y for _, y in g.cells]
                f.write(f"@gate {g.name} {g.d} {min(xs)} {min(ys)} {max(xs)} {max(ys)}\n")
        for b in blocks_sorted:
            line = f"{b.x} {b.y} {b.w} {b.h} {b.weight:.2f}"
            if b.shape is not None:
                s = set(b.shape)
                line += " " + "".join("1" if (a, r) in s else "0" for r in range(b.h) for a in range(b.w))
            f.write(line + "\n")


def save_problem(path: str, gw: int, gh: int, blocks: List[Block]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blocks_sorted = sorted(blocks, key=lambda b: not b.is_target)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{gw} {gh} 1\n")
        for b in blocks_sorted:
            f.write(f"{b.x} {b.y} {b.w} {b.h} {b.weight:.2f}\n")

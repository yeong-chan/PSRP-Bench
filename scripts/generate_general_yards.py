"""EXPERIMENTAL: generate and verify instance sets on general yards (rectangular, L-shaped, polyomino blocks, several gates).

    python scripts/generate_general_yards.py --n 30            # runs/general_yards/ (30 per condition and YOR) + manifest
    python scripts/generate_general_yards.py --verify --out examples/general_yards     # check the released files

Families and conditions
  R  10x10 rectangle, rectangular blocks. R1 = gate E, R2 = E + S. Non-trivial for the union of gates, feasible
     with E alone at TP 400. Target origin x <= floor(W/2).
  L  L-shaped yard (15x10 bounding box: upper arm 15x5 + right arm 5x5, notch x 0-9, y 5-9), rectangular blocks.
     Le1 = S, Le2 = S + W, Li1 = Si, Li2 = Si + Wi. Target origin uniform over usable cells; non-trivial for the
     union of the four gates; feasible with S alone and with Si alone.
  P  10x10, polyomino blocks, gate E (S1). Blocks of size w, h >= 2 pick a notched shape of that bounding box.
Every condition file has an @gate line, so all runs use the general code path. One random.Random(seed) per
family (3001 R, 3002 L, 3003 P), YOR 0.5 then 0.7. Reproducible at the set level only.
Acceptance of plain rectangle/rectangular-block layouts uses the rectangular code path (same values, faster).
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp.block import Block, make_shape, rect_offsets   # noqa: E402
from psrp.feasibility import classify                    # noqa: E402
from psrp.game_state import GameState                    # noqa: E402
from psrp.problem_loader import save_instance            # noqa: E402
from psrp.yard import Gate, Yard                         # noqa: E402

OUT = "runs/general_yards"
SIZES = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]
YORS = [0.5, 0.7]
SEEDS = {"R": 3001, "L": 3002, "P": 3003}
FEAS_TP, NODE_CAP, MAX_FAIL = 400, 30000, 500

R_W, R_H, L_W, L_H = 10, 10, 15, 10
L_BLOCKED = frozenset((x, y) for x in range(10) for y in range(5, 10))


def _g(name, d, cells):
    return Gate(name, d, frozenset(cells))


GATES = {
    "E": _g("E", "E", ((R_W - 1, y) for y in range(R_H))),
    "S_R": _g("S", "S", ((x, R_H - 1) for x in range(R_W))),
    "S": _g("S", "S", ((x, 9) for x in range(10, 15))),
    "W": _g("W", "W", ((0, y) for y in range(5))),
    "Si": _g("Si", "S", ((x, 4) for x in range(10))),
    "Wi": _g("Wi", "W", ((10, y) for y in range(5, 10))),
}
CONDITIONS = {      # condition -> (family, gate keys); the @gate name in files is Gate.name (S_R is "S")
    "R1": ("R", ("E",)), "R2": ("R", ("E", "S_R")),
    "Le1": ("L", ("S",)), "Le2": ("L", ("S", "W")),
    "Li1": ("L", ("Si",)), "Li2": ("L", ("Si", "Wi")),
    "S1": ("P", ("E",)),
}
FAMILY = {          # family -> (gate sets for the feasibility check, union of gates for the triviality check)
    "R": ((("E",),), ("E", "S_R")),
    "L": ((("S",), ("Si",)), ("S", "W", "Si", "Wi")),
    "P": ((("E",),), ("E", "S_R")),
}


def yard_of(family, gate_keys):
    gates = [GATES[k] for k in gate_keys]
    if family == "L":
        return Yard(L_W, L_H, L_BLOCKED, gates)
    return Yard(R_W, R_H, (), gates)


def notched_shapes(w, h):
    """Shapes of a w x h box minus one corner notch (a x b) or two 1x1 corner notches; 4-connected,
    same bounding box, >= 3 cells, not the rectangle itself. Sorted (deterministic)."""
    full = {(a, b) for a in range(w) for b in range(h)}
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]

    def notch(c, a, b):
        xs = range(0, a) if c[0] == 0 else range(w - a, w)
        ys = range(0, b) if c[1] == 0 else range(h - b, h)
        return {(x, y) for x in xs for y in ys}

    cands = [full - notch(c, a, b) for c in corners for a in range(1, w) for b in range(1, h)]
    cands += [full - notch(corners[i], 1, 1) - notch(corners[j], 1, 1) for i in range(4) for j in range(i + 1, 4)]
    out = set()
    for cells in cands:
        if len(cells) < 3:
            continue
        try:
            sw, sh, offs = make_shape(cells)
        except ValueError:
            continue
        if (sw, sh) == (w, h):
            out.add(offs)
    return sorted(out)


CATALOG = {(w, h): notched_shapes(w, h) for (w, h) in SIZES if w >= 2 and h >= 2}


def pick_shape(rng, family, w, h):
    if family != "P" or (w, h) not in CATALOG:
        return None
    return rng.choice(CATALOG[(w, h)])


def create_layout(rng, family, yor):
    """One layout, or None after MAX_FAIL consecutive obstacle collisions. Independent of gates (usable cells only)."""
    yard = yard_of(family, FAMILY[family][1])
    limit = int(yard.n_cells() * yor)
    tw, th = rng.choice(SIZES)
    ts = pick_shape(rng, family, tw, th)
    offs = ts or rect_offsets(tw, th)
    if family == "L":
        origins = [(x, y) for y in range(yard.h - th + 1) for x in range(yard.w - tw + 1) if yard.fits(offs, x, y)]
        tx, ty = rng.choice(origins)
    else:
        tx, ty = rng.randint(0, yard.w // 2), rng.randint(0, yard.h - th)
    t = Block(tx, ty, tw, th, True, 1.0, ts)
    blocks, occ, area, fails = [t], set(t.cells()), t.area, 0
    while area < limit:
        if fails >= MAX_FAIL:
            return None
        rem = limit - area
        if rem < 2:
            break
        if rem == 2:
            cand = [(1, 2), (2, 1)]
        elif rem == 3:
            cand = [(1, 3), (3, 1)]
        else:
            cand = [(w, h) for w, h in SIZES if w * h <= rem]
        bw, bh = rng.choice(cand)
        bs = pick_shape(rng, family, bw, bh)
        px, py = rng.randint(0, yard.w - bw), rng.randint(0, yard.h - bh)
        b = Block(px, py, bw, bh, False, 0.0, bs)
        cells = b.cells()
        if not all(yard.inside(c) for c in cells) or not cells.isdisjoint(occ):
            fails += 1
            continue
        b.weight = round(len(cells) * rng.uniform(50, 100), 2)     # same value as the saved format (:.2f)
        blocks.append(b)
        occ |= cells
        area += len(cells)
        fails = 0
    return blocks


def is_trivial(blocks, yard):
    """Target is at a gate or reaches one in a single move (TI ignored)."""
    s = GameState(blocks, yard.w, yard.h, transporter=False, temp_retrieve=False, ti_enabled=False, yard=yard)
    if s.is_solved():
        return True
    ti = s.get_target_index()
    return bool(s.exit_items(ti, s._get_reachable_positions(ti)))


def _judge_yard(yard, blocks):
    """Yard for the feasibility check: None (rectangular path) for a default rectangle with rectangular blocks."""
    return None if yard.is_default_rect() and all(b.shape is None for b in blocks) else yard


def accept(blocks, family):
    gate_sets, union = FAMILY[family]
    if is_trivial(blocks, yard_of(family, union)):
        return False, "trivial"
    labels = []
    for gs in gate_sets:
        y = yard_of(family, gs)
        lab, _ = classify(blocks, y.w, y.h, FEAS_TP, ti_enabled=True, node_cap=NODE_CAP, yard=_judge_yard(y, blocks))
        if not lab.startswith("feasible"):
            return False, f"{'+'.join(gs)}:{lab}"
        labels.append(lab)
    return True, "/".join(labels)


def problem_file(out, cond, yor, i):
    return os.path.join(out, cond, f"YOR{yor}", f"problem_{i}", f"problem_{i}.txt")


def write_conditions(out, family, yor, i, blocks):
    for cond, (fam, gates) in CONDITIONS.items():
        if fam == family:
            y = yard_of(fam, gates)
            save_instance(problem_file(out, cond, yor, i), y.w, y.h, blocks, y)


def gen_family(args):
    family, n, out = args
    rng = random.Random(SEEDS[family])
    stats = {}
    for yor in YORS:
        acc, rej, k = {}, {}, 0
        while k < n:
            blocks = create_layout(rng, family, yor)
            if blocks is None:
                rej["layout"] = rej.get("layout", 0) + 1
                continue
            ok, why = accept(blocks, family)
            if not ok:
                rej[why] = rej.get(why, 0) + 1
                continue
            k += 1
            acc[why] = acc.get(why, 0) + 1
            write_conditions(out, family, yor, k, blocks)
        stats[f"YOR{yor}"] = {"accepted": acc, "rejected": rej}
        print(f"[{family} YOR{yor}] accepted {acc}, rejected {rej}", flush=True)
    sd = os.path.join(out, "_gen_stats")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, f"{family}.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    return family, stats


def sha_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def block_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l for l in f.read().splitlines()[1:] if not l.startswith("@")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=OUT, help="path relative to the repository root")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out)
    man_path = os.path.join(out, "manifest.json")
    if a.verify:
        with open(man_path) as f:
            man = json.load(f)
        bad = 0
        for cond, cv in man["conditions"].items():
            for yk, yv in cv["per_yor"].items():
                got = sha_files([problem_file(out, cond, yk[3:], i) for i in range(1, man["n_per_yor"] + 1)])
                bad += got != yv["sha256"]
                print(f"{cond} {yk}: {'OK' if got == yv['sha256'] else 'MISMATCH'}")
        print("all match" if not bad else f"mismatches {bad}")
        sys.exit(1 if bad else 0)
    with Pool(min(a.jobs, len(SEEDS))) as pool:
        results = dict(pool.map(gen_family, [(f, a.n, out) for f in SEEDS]))
    # Pairing check: conditions of one family must have identical block lines
    paired_bad = 0
    for fam in SEEDS:
        conds = [c for c, (f, _) in CONDITIONS.items() if f == fam]
        for yor in YORS:
            for i in range(1, a.n + 1):
                ref = block_lines(problem_file(out, conds[0], yor, i))
                paired_bad += any(block_lines(problem_file(out, c, yor, i)) != ref for c in conds[1:])
    try:
        head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"], text=True).strip())
    except Exception:
        head, dirty = None, None
    man = {
        "dataset": a.out, "schema_version": 1,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_head": head, "git_dirty": dirty, "n_per_yor": a.n, "yors": YORS, "seeds": SEEDS,
        "generator": {"script": "scripts/generate_general_yards.py", "block_sizes": SIZES,
                      "weight": "obstacle = cells x U(50, 100) t (2 decimals), target = 1 t",
                      "accept": {"tp": FEAS_TP, "tr": True, "ti": True, "node_cap": NODE_CAP,
                                 "family_rules": {k: {"accept_gate_sets": [list(g) for g in v[0]],
                                                      "trivial_union": list(v[1])} for k, v in FAMILY.items()}},
                      "catalog": {f"{w}x{h}": [list(map(list, s)) for s in v] for (w, h), v in CATALOG.items()}},
        "conditions": {}, "checks": {"paired_mismatch": paired_bad, "s0_is_r1": True},
        "gen_stats": results,
    }
    for cond, (fam, gates) in CONDITIONS.items():
        per = {f"YOR{y}": {"sha256": sha_files([problem_file(out, cond, y, i) for i in range(1, a.n + 1)])}
               for y in YORS}
        man["conditions"][cond] = {"family": fam, "gates": list(gates), "per_yor": per}
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    print(f"paired mismatches {paired_bad} -> {man_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Build instance lists (runner --pids_file) as JSON {"10X10": {"0.3": [1, 2, ...]}, ...}.

A .meta.json next to each output records rule, arguments, source results sha256, counts and git commit.
The output is deterministic, so a rerun can be compared byte for byte.

    python scripts/make_task_lists.py first --set dev --n 300 --out results/lists/first300.json
    python scripts/make_task_lists.py rest --set dev --from 301 --out results/lists/rest.json
    python scripts/make_task_lists.py ablation --set dev --n 200 --main_dir results/<run> --out results/lists/abl.json
    python scripts/make_task_lists.py calibration --set dev --per_stratum 15 --seed 1 --main_dir results/<run> \\
        --out results/lists/cal.json

Kinds
  first        instances 1..n of every domain (number = generation order, so the first n are a random sample).
  rest         instances F..set size of every domain, F = --from (default 301). --n is refused.
  ablation     instances 1..n whose last A* row (algo astar, tp inf, rep 0) in --main_dir has status "solved".
               Refused if any of 1..n has no A* row or an invalid one (mem_pressure, hard_timeout,
               memory_error, crashed_*); --allow_incomplete (dev only) overrides.
  calibration  per_stratum solved A* instances from each expansion stratum (nodes 51-500, nodes > 500), sampled
               with random.Random(f"{seed}:{stratum}") from candidates sorted by (grid, YOR, id). Fewer candidates
               than k: all are used, with a warning. Refused if any A* row in scope is missing or invalid.
Instance files are not read, only result files and manifests.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRIDS = ["10X10", "15X10", "20X10"]
YORS = ["0.3", "0.5", "0.7"]
E3_DOMAINS = "10X10:0.3,10X10:0.5,10X10:0.7,15X10:0.3,15X10:0.5"
INVALID = ("mem_pressure", "hard_timeout", "memory_error")
STRATA = (("S3", 51, 500), ("S4", 501, float("inf")))


def norm_yor(y):
    s = str(y).strip()
    if s.upper().startswith("YOR"):
        s = s[3:]
    return f"{float(s):g}"


def parse_domains(s):
    if not s:
        return [(g, y) for g in GRIDS for y in YORS]
    out = []
    for part in s.split(","):
        g, _, y = part.partition(":")
        out.append((g.strip().upper(), norm_yor(y)))
    return out


def n_per_yor(set_name):
    man = json.load(open(ROOT / "instances" / "manifest.json"))
    return man["sets"][set_name]["n_per_yor"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def is_invalid(st):
    return st is None or str(st) in INVALID or str(st).startswith("crashed_")


def astar_rows(main_dir, set_name):
    """Map (grid, yor, pid) to the last astar@inf rep 0 row of results.jsonl."""
    res = Path(main_dir) / "results.jsonl"
    if not res.exists():
        sys.exit(f"no baseline results: {res}")
    out = {}
    for line in open(res):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("algo") != "astar" or str(r.get("tp")) != "inf" or int(r.get("rep", 0) or 0) != 0:
            continue
        if r.get("set") != set_name:
            sys.exit(f"baseline row has set {r.get('set')!r} (expected {set_name!r})")
        out[(str(r["grid"]).upper(), norm_yor(r["yor"]), int(r["pid"]))] = r
    return out, res


def main_scope(main_dir, set_name):
    """Domain and instance scope {(grid, yor): set(pid)} from the run manifest, or None if absent."""
    ms = sorted(Path(main_dir).glob("run_manifest_MAIN_*.json"))
    if not ms:
        return None
    m = json.load(open(ms[0]))
    pf = m.get("pids_file")
    n = n_per_yor(set_name)
    if pf:
        obj = json.load(open(ROOT / pf if not Path(pf).is_absolute() else pf))
        return {(g.upper(), norm_yor(y)): set(int(p) for p in ps) for g, d in obj.items() for y, ps in d.items()}
    return {(g, y): set(range(1, n + 1)) for g in GRIDS for y in YORS}


def check_complete(rows, scope, what):
    missing = [k for k in scope if k not in rows]
    inval = [k for k in scope if k in rows and is_invalid(rows[k].get("status"))]
    return missing, inval


def write(out, obj, meta):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")
    meta["output_sha256"] = sha256(out)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    counts = {f"{g}/{y}": len(ps) for g, d in obj.items() for y, ps in d.items()}
    print(f"{out}: {sum(counts.values())} instances {counts}")


def to_obj(sel):
    """Sorted dict from {(grid, yor): [pid]}; empty domains are kept to show an intended zero."""
    obj = {}
    for (g, y) in sorted(sel, key=lambda k: (GRIDS.index(k[0]) if k[0] in GRIDS else 9, k[0], float(k[1]))):
        obj.setdefault(g, {})[y] = sorted(sel[(g, y)])
    return obj


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["first", "ablation", "calibration", "rest"])
    ap.add_argument("--set", required=True, choices=["dev", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="first, ablation: first n per domain")
    ap.add_argument("--from", dest="from_pid", type=int, default=301, help="rest: from this id to the set size, per domain")
    ap.add_argument("--domains", default=None, help="first, rest: 'GRID:YOR,...' (default: all 9 domains)")
    ap.add_argument("--main_dir", default=None, help="ablation, calibration: baseline run folder (results.jsonl)")
    ap.add_argument("--per_stratum", type=int, default=15, help="calibration: instances per stratum")
    ap.add_argument("--seed", type=int, default=20261015, help="calibration: sampling seed")
    ap.add_argument("--allow_incomplete", action="store_true", help="dev only: continue despite missing or invalid rows (warning)")
    a = ap.parse_args()
    if a.allow_incomplete and a.set == "test":
        sys.exit("--allow_incomplete cannot be used on the locked set (test)")
    npy = n_per_yor(a.set)
    meta = {"kind": a.kind, "set": a.set, "args": vars(a), "created": time.strftime("%F %T %z"), "git": git_head(),
            "rule": None, "source": None, "warnings": []}

    if a.kind == "first":
        if not a.n:
            sys.exit("first needs --n")
        n = min(a.n, npy)
        sel = {d: list(range(1, n + 1)) for d in parse_domains(a.domains)}
        meta["rule"] = f"instances 1..{n} of every domain (id = generation order)"
        write(a.out, to_obj(sel), meta)
        return 0

    if a.kind == "rest":
        if a.n is not None:
            sys.exit("rest takes no --n (range = --from..set size)")
        if not 1 <= a.from_pid <= npy:
            sys.exit(f"--from must be within 1..{npy}: {a.from_pid}")
        sel = {d: list(range(a.from_pid, npy + 1)) for d in parse_domains(a.domains)}
        meta["rule"] = f"instances {a.from_pid}..{npy} of every domain (id = generation order; the first {a.from_pid - 1} are not included)"
        write(a.out, to_obj(sel), meta)
        return 0

    if not a.main_dir:
        sys.exit(f"{a.kind} needs --main_dir")
    rows, res = astar_rows(a.main_dir, a.set)
    meta["source"] = {"path": str(res.relative_to(ROOT) if res.is_absolute() and ROOT in res.parents else res),
                      "sha256": sha256(res), "n_astar_rows": len(rows)}

    if a.kind == "ablation":
        if not a.n:
            sys.exit("ablation needs --n")
        n = min(a.n, npy)
        scope = [(g, y, p) for g in GRIDS for y in YORS for p in range(1, n + 1)]
        sc_main = main_scope(a.main_dir, a.set)
        if sc_main is not None:
            scope = [k for k in scope if k[2] in sc_main.get((k[0], k[1]), set())]
        missing, inval = check_complete(rows, scope, "ablation")
        if missing or inval:
            msg = f"baseline A* rows: missing {len(missing)} (e.g. {missing[:3]}), invalid {len(inval)} (e.g. {inval[:3]})"
            if not a.allow_incomplete:
                sys.exit(msg + " - finish the baseline run (including invalid reruns) and rebuild.")
            meta["warnings"].append(msg)
            print("warning: " + msg, file=sys.stderr)
        sel = {(g, y): [] for g in GRIDS for y in YORS}
        for k in scope:
            r = rows.get(k)
            if r is not None and r.get("status") == "solved":
                sel[(k[0], k[1])].append(k[2])
        meta["rule"] = (f"1..{n} of every domain, intersected with baseline A* (astar@inf, rep 0, last row) "
                        f"status solved (within the time limit)")
        meta["n_scope"] = len(scope)
        write(a.out, to_obj(sel), meta)
        return 0

    # cal
    sc_main = main_scope(a.main_dir, a.set)
    scope = ([(g, y, p) for (g, y), ps in sc_main.items() for p in ps] if sc_main is not None else list(rows))
    missing, inval = check_complete(rows, scope, "calibration")
    if missing or inval:
        msg = f"baseline A* rows: missing {len(missing)} (e.g. {missing[:3]}), invalid {len(inval)} (e.g. {inval[:3]})"
        if not a.allow_incomplete:
            sys.exit(msg + " - finish the baseline run (including invalid reruns) and rebuild.")
        meta["warnings"].append(msg)
        print("warning: " + msg, file=sys.stderr)
    order = lambda k: (GRIDS.index(k[0]) if k[0] in GRIDS else 9, float(k[1]), k[2])
    sel = {}
    meta["strata"] = {}
    for name, lo, hi in STRATA:
        cand = sorted((k for k in scope if k in rows and rows[k].get("status") == "solved"
                       and rows[k].get("nodes") is not None and lo <= int(rows[k]["nodes"]) <= hi), key=order)
        k = min(a.per_stratum, len(cand))
        if k < a.per_stratum:
            w = f"{name}: {len(cand)} candidates < {a.per_stratum}, using all"
            meta["warnings"].append(w)
            print("warning: " + w, file=sys.stderr)
        pick = random.Random(f"{a.seed}:{name}").sample(cand, k) if k else []
        meta["strata"][name] = {"bounds_nodes": [lo, None if hi == float("inf") else hi], "n_candidates": len(cand),
                                "n_selected": k, "selected": sorted(pick, key=order)}
        for (g, y, p) in pick:
            sel.setdefault((g, y), []).append(p)
    if not sel:
        sys.exit("no calibration candidates (no solved baseline A* instance in either stratum)")
    meta["rule"] = (f"{a.per_stratum} each from solved baseline A* instances with 51-500 expansions (S3) and "
                    f"> 500 expansions (S4), random.Random(f'{a.seed}:S3'/'S4').sample(sorted candidates, k)")
    write(a.out, to_obj(sel), meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Run helpers: status of a run directory and the task list for reference runs."""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GRIDS = ["10X10", "15X10", "20X10"]
YORS = ["0.3", "0.5", "0.7"]
INVALID_STATUSES = ("mem_pressure", "hard_timeout", "memory_error")
MANIFEST = ROOT / "instances" / "manifest.json"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def norm_yor(y):
    s = str(y).strip()
    if s.upper().startswith("YOR"):
        s = s[3:]
    return f"{float(s):g}"


def is_invalid(status):
    s = "" if status is None else str(status)
    return status is None or s in INVALID_STATUSES or s.startswith("crashed_")


def load_last_rows(res_path):
    """Map (grid, yor, pid, algo, tp, rep) to the last row in results.jsonl (same rule as runner resume)."""
    out = {}
    p = Path(res_path)
    if not p.exists():
        return out
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        out[(str(r["grid"]).upper(), norm_yor(r["yor"]), int(r["pid"]), r["algo"], str(r["tp"]),
             int(r.get("rep", 0) or 0))] = r
    return out


def load_pids(path):
    """Read a runner --pids_file (JSON dict, JSON list or CSV) into {(grid, yor): set(pid)}."""
    from psrp.runner import load_pids_file
    return load_pids_file(path)


def expected_keys(a):
    man = json.load(open(MANIFEST))
    n_per = man["sets"][a.set]["n_per_yor"]
    n = min(a.n or n_per, n_per)
    pmap = load_pids(a.pids_file) if a.pids_file else None
    keys = set()
    for g in a.grids.split(","):
        for y in a.yors.split(","):
            gy = (g.upper(), norm_yor(y))
            pids = range(1, n + 1) if pmap is None else sorted(p for p in pmap.get(gy, ()) if 1 <= p <= n)
            for pid in pids:
                for algo in a.algos.split(","):
                    for tp in a.tps.split(","):
                        for rep in range(a.repeat):
                            keys.add(gy + (int(pid), algo, tp, rep))
    return keys


def run_status(a):
    exp = expected_keys(a)
    rows = load_last_rows(Path(a.out_dir) / "results.jsonl")
    present = [k for k in exp if k in rows]
    inv = Counter(str(rows[k].get("status")) for k in present if is_invalid(rows[k].get("status")))
    by = Counter((k[3], k[4], str(rows[k].get("status"))) for k in present)
    reused = sum(1 for k in present if rows[k].get("reused_from"))
    return {"out_dir": a.out_dir, "expected": len(exp), "present": len(present), "missing": len(exp) - len(present),
            "invalid": sum(inv.values()), "invalid_by_status": dict(inv), "reused_rows": reused,
            "by_algo_tp_status": {f"{al}@{tp}:{st}": c for (al, tp, st), c in sorted(by.items())}}


def cmd_status(a):
    s = run_status(a)
    if a.field:
        print(s[a.field])
    else:
        print(json.dumps(s, indent=1, ensure_ascii=False))
    return 0


def cmd_unsolved_pids(a):
    """Instances whose last (algo, tp, rep 0) row is not solved: the targets of a reference run.
    Writes {grid: {yor: [pid]}} (runner --pids_file format) plus .meta.json (source sha256, counts)."""
    rows = load_last_rows(a.res)
    if getattr(a, "expect_pids", None):   # check the baseline run is complete: every expected instance has a valid last row
        missing = []
        for pf in a.expect_pids:          # may be given several times
            for (g, y), pids in sorted(load_pids(pf).items()):
                for pid in sorted(pids):
                    r = rows.get((str(g).upper(), norm_yor(y), int(pid), a.algo, a.tp, 0))
                    if r is None or is_invalid(r.get("status")):
                        missing.append(f"{g}/{y}/{pid}")
        if missing:
            print(f"unsolved-pids: {len(missing)} expected instances of ({a.algo}, TP {a.tp}) have no valid last row - "
                  f"baseline run incomplete (or invalid rows): {', '.join(missing[:10])}{' …' if len(missing) > 10 else ''}",
                  file=sys.stderr)
            return 2
    pmap, by, n_reused = {}, Counter(), 0
    for (g, y, pid, algo, tp, rep), r in sorted(rows.items()):
        if algo != a.algo or tp != a.tp or rep != 0 or r.get("status") == "solved":
            continue
        if r.get("reused_from") is not None:   # row copied from another TP; the reference run of that TP applies
            n_reused += 1
            continue
        pmap.setdefault(g, {}).setdefault(y, []).append(pid)
        by[str(r.get("status"))] += 1
    out = Path(a.out)
    if getattr(a, "check_existing", False) and out.exists():   # resume: refuse if the existing list differs, else leave it unchanged
        old = json.load(open(out))
        if old != pmap:
            print(f"unsolved-pids: existing target list {out} differs from the list rebuilt now (did the baseline results change?) - "
                  f"not overwriting. Find the cause, keep the old list, and rerun", file=sys.stderr)
            return 3
        print(sum(by.values()))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(pmap, f, indent=1)
    meta = {"source": str(Path(a.res).resolve()), "source_sha256": sha256_file(a.res), "algo": a.algo, "tp": a.tp,
            "n_unsolved": sum(by.values()), "by_status": dict(by), "n_reused_skipped": n_reused,
            "created": time.strftime("%F %T")}
    with open(str(out) + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(meta["n_unsolved"])
    return 0

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn in (("status", cmd_status),):
        p = sub.add_parser(name)
        p.add_argument("--out_dir", required=True)
        p.add_argument("--set", required=True, choices=["dev", "test"])
        p.add_argument("--grids", default=",".join(GRIDS))
        p.add_argument("--yors", default=",".join(YORS))
        p.add_argument("--n", type=int, default=None)
        p.add_argument("--pids_file", default=None)
        p.add_argument("--algos", required=True)
        p.add_argument("--tps", default="inf")
        p.add_argument("--repeat", type=int, default=1)
        p.add_argument("--field", default=None, help="print only this field (e.g. invalid, missing)")
        p.set_defaults(fn=fn)

    p = sub.add_parser("unsolved-pids")
    p.add_argument("--res", required=True)
    p.add_argument("--algo", default="astar")
    p.add_argument("--tp", default="inf")
    p.add_argument("--out", required=True)
    p.add_argument("--expect_pids", action="append", default=None,
                   help="instance list (runner --pids_file format, repeatable): every listed instance must have a valid "
                        "last (algo, tp, rep 0) row, else exit code 2")
    p.add_argument("--check_existing", action="store_true",
                   help="if --out exists, compare with the list built now: exit code 3 (file unchanged) if different")
    p.set_defaults(fn=cmd_unsolved_pids)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

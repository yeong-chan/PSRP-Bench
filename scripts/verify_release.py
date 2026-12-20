#!/usr/bin/env python
"""Verify the integrity of a PSRP-Bench checkout.

    python scripts/verify_release.py             # digests, checksums, plan validation (about a minute)
    python scripts/verify_release.py --full      # also rebuild reference/ from results/ and compare
    python scripts/verify_release.py --write_checksums   # maintainers: rewrite CHECKSUMS.sha256

Checks:
  1. the domain digests of all instance files equal instances/manifest.json and instances/test/LOCKED.json, and
     those of examples/general_yards/ equal its manifest.json;
  2. every data file listed in CHECKSUMS.sha256 has its listed SHA-256, and no data file is unlisted;
  3. every row of reference/<set>/reference_solutions.csv names an existing instance with the right digest, and every
     plan in reference/<set>/plans.jsonl.gz passes psrp.validate against the released lower bounds;
  4. (--full) scripts/export_reference.py rebuilds reference/<set>/ byte for byte from results/<set>/.
"""
import argparse
import csv
import filecmp
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKSUMS = ROOT / "CHECKSUMS.sha256"
GEN = ROOT / "examples" / "general_yards"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def data_files():
    inst = ROOT / "instances"
    files = [inst / "manifest.json", inst / "test" / "LOCKED.json"] + sorted((inst / "_gen_stats").glob("*"))
    files.append(GEN / "manifest.json")
    for top in ("reference", "results"):
        files += sorted(p for p in (ROOT / top).rglob("*") if p.is_file())
    return [p for p in files if p.is_file()]


def check_digests():
    man = json.loads((ROOT / "instances" / "manifest.json").read_text())
    lock = json.loads((ROOT / "instances" / "test" / "LOCKED.json").read_text())
    bad = 0
    for s, sv in man["sets"].items():
        for g, gv in sv["grids"].items():
            for y, yv in gv["per_yor"].items():
                h = hashlib.sha256()
                for i in range(1, sv["n_per_yor"] + 1):
                    h.update((ROOT / "instances" / s / g / y / f"problem_{i}" / f"problem_{i}.txt").read_bytes())
                ok = h.hexdigest() == yv["sha256"] and (s != "test" or lock["sha256_by_grid_yor"][g][y] == yv["sha256"])
                bad += not ok
                if not ok:
                    print(f"  digest mismatch: {s} {g} {y}")
    gen = json.loads((GEN / "manifest.json").read_text())
    for c, cv in gen["conditions"].items():
        for y, yv in cv["per_yor"].items():
            h = hashlib.sha256()
            for i in range(1, gen["n_per_yor"] + 1):
                h.update((GEN / c / y / f"problem_{i}" / f"problem_{i}.txt").read_bytes())
            if h.hexdigest() != yv["sha256"]:
                print(f"  digest mismatch: general_yards {c} {y}")
                bad += 1
    return bad


def check_checksums():
    listed = {}
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            h, p = line.split(maxsplit=1)
            listed[p.strip()] = h
    present = {str(p.relative_to(ROOT)) for p in data_files()}
    bad = 0
    for p, h in sorted(listed.items()):
        if not (ROOT / p).is_file():
            print(f"  missing: {p}")
            bad += 1
        elif sha256(ROOT / p) != h:
            print(f"  checksum mismatch: {p}")
            bad += 1
    for p in sorted(present - set(listed)):
        print(f"  not listed: {p}")
        bad += 1
    return bad


def check_reference(set_name):
    csv_path = ROOT / "reference" / set_name / "reference_solutions.csv"
    plans = ROOT / "reference" / set_name / "plans.jsonl.gz"
    if not csv_path.exists():
        return 0
    bad, cache = 0, {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            p = ROOT / "instances" / r["set"] / r["grid"] / f"YOR{r['yor']}" / f"problem_{r['id']}" / f"problem_{r['id']}.txt"
            if p not in cache:
                cache[p] = sha256(p) if p.is_file() else None
            if cache[p] != r["instance_sha256"]:
                print(f"  instance digest differs: {r['grid']} {r['yor']} {r['id']}")
                bad += 1
    res = subprocess.run([sys.executable, "-m", "psrp.validate", str(plans), "--lb_csv", str(csv_path)],
                         cwd=ROOT, capture_output=True, text=True)
    print("  " + (res.stdout.strip().splitlines() or ["no output"])[-1])
    return bad + (res.returncode != 0)


def check_rebuild(set_name):
    if not (ROOT / "results" / set_name / "reference_runs.jsonl.gz").exists():
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        res = subprocess.run([sys.executable, "scripts/export_reference.py", "--set", set_name, "--out_dir", tmp],
                             cwd=ROOT, capture_output=True, text=True)
        if res.returncode:
            print(res.stdout[-2000:] + res.stderr[-2000:])
            return 1
        bad = 0
        for name in ("reference_solutions.csv", "plans.jsonl.gz"):
            same = filecmp.cmp(Path(tmp) / name, ROOT / "reference" / set_name / name, shallow=False)
            print(f"  {set_name}/{name}: {'identical' if same else 'DIFFERS'}")
            bad += not same
        return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--write_checksums", action="store_true")
    a = ap.parse_args()
    if a.write_checksums:
        lines = [f"{sha256(p)}  {p.relative_to(ROOT)}" for p in data_files()]
        CHECKSUMS.write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} files -> {CHECKSUMS.name}")
        return 0
    steps = [("instance digests", check_digests), ("data checksums", check_checksums)]
    steps += [(f"reference/{s}", lambda s=s: check_reference(s)) for s in ("dev", "test")]
    if a.full:
        steps += [(f"rebuild reference/{s}", lambda s=s: check_rebuild(s)) for s in ("dev", "test")]
    total = 0
    for name, fn in steps:
        print(f"[{name}]", flush=True)
        n = fn()
        total += n
        print(f"  {'ok' if n == 0 else f'{n} problems'}", flush=True)
    print("release verified" if total == 0 else f"{total} problems")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Run every test module (tests/test_*.py) in its own process and summarize.

    python scripts/run_tests.py            # all modules (about 5 minutes)
    python scripts/run_tests.py --quick    # skip the slow ones
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SLOW = {"test_hd_dominance", "test_feasibility"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip " + ", ".join(sorted(SLOW)))
    a = ap.parse_args()
    mods = sorted(p.stem for p in (ROOT / "tests").glob("test_*.py"))
    if a.quick:
        mods = [m for m in mods if m not in SLOW]
    failed = []
    for m in mods:
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-m", f"tests.{m}"], cwd=ROOT, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {m:<22} {time.perf_counter() - t0:6.1f} s  {last}", flush=True)
        if r.returncode:
            failed.append(m)
            print(r.stdout[-3000:] + r.stderr[-3000:])
    print(f"{len(mods) - len(failed)}/{len(mods)} modules passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

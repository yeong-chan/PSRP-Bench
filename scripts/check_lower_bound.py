#!/usr/bin/env python
"""Re-check a released lower bound with the released A*.

A* is run on one instance and payload level until it has made the recorded number of expansions (lb_expansions in
reference/<set>/reference_solutions.csv, or --expansions). The smallest key on OPEN at that point is a lower bound on
the optimal cost; it must be at least the released bound. The run needs about as much memory as the run that produced
the bound (up to 24 GiB for the reference runs).

    python scripts/check_lower_bound.py --set test --grid 20X10 --yor 0.7 --id 5 --tp inf
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from psrp.problem_loader import load_instance  # noqa: E402
from psrp.runner import make_solver, problem_path, tp_value  # noqa: E402


def released_row(set_name, grid, yor, pid, tp):
    path = ROOT / "reference" / set_name / "reference_solutions.csv"
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["grid"], r["yor"], r["id"], r["tp"]) == (grid, yor, str(pid), tp):
                return r
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["dev", "test"], required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--yor", required=True)
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--tp", required=True, help="inf, 600 or 400")
    ap.add_argument("--expansions", type=int, default=None, help="default: lb_expansions of the released row")
    ap.add_argument("--lb", type=float, default=None, help="default: lb of the released row")
    ap.add_argument("--M", type=float, default=10000.0)
    a = ap.parse_args()
    row = released_row(a.set, a.grid, a.yor, a.id, a.tp)
    n_exp = a.expansions if a.expansions is not None else int(float(row["lb_expansions"])) \
        if row and row.get("lb_expansions") else None
    lb = a.lb if a.lb is not None else float(row["lb"]) if row and row.get("lb") else None
    if n_exp is None or lb is None:
        sys.exit("No open row with lb and lb_expansions for this instance and level; give --expansions and --lb.")
    gw, gh, blocks, yard = load_instance(str(problem_path(a.set, a.grid, a.yor, a.id)))
    solver, algo, lazy = make_solver("astar", gw, gh, a.M, yard)
    t0 = time.perf_counter()
    path = solver.solve(blocks, algo=algo, transporter=tp_value(a.tp), temp_retrieve=True, ti_enabled=True,
                        node_limit=n_exp, time_limit=None, lazy=lazy, access="last")
    s = solver.stats
    if path:
        J = path[-1].move_count * a.M + path[-1].total_distance
        print(f"A* finished before {n_exp} expansions: optimal cost {J:.0f} (released bound {lb:.0f})")
        return 0 if J >= lb else 1
    ok = s["status"] == "node_limit" and s["lb_raw"] >= lb
    print(f"status {s['status']}, expansions {s['nodes']}, smallest OPEN key {s['lb_raw']:.0f}, released bound "
          f"{lb:.0f}, {time.perf_counter() - t0:.0f} s: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

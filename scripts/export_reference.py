#!/usr/bin/env python
"""Build the reference solutions of a set from its baseline and reference runs.

Writes reference/<set>/reference_solutions.csv (one row per instance and payload level) and
reference/<set>/plans.jsonl.gz (format psrp-plan/1): for an optimal instance the plan of the A* run that proved
optimality, otherwise the cheapest plan of any released method.

    python scripts/export_reference.py --set test
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from psrp import analysis as A  # noqa: E402

VERSION = "1.0.0"
M = A.DEFAULT_M
BASELINE_MEM_GIB = 12.0
TIME_LIMIT_S = 300.0
METHOD = {"astar": "A*", "wa_1.05": "WA*(1.05)", "wa_1.2": "WA*(1.2)", "wa_1.5": "WA*(1.5)", "wa_2": "WA*(2)",
          "gbfs": "GBFS", "mbpr": "MBP-R", "astar" + A.REF_SUFFIX: "A* (reference run)"}
COLUMNS = ["set", "grid", "yor", "id", "instance_sha256", "tp", "stratum", "certificate", "J_opt", "K_opt", "D_opt",
           "lb", "lb_source", "lb_expansions", "plan_J", "plan_K", "plan_D", "plan_method", "plan_id", "move_certified",
           "decided_by", "run_level", "astar_baseline_outcome", "reference_outcome", "expansions", "generated", "h_evals",
           "reinsertions", "peak_rss_mb", "mem_cap_gib", "code_version"]


def read_rows(path, src):
    rows = []
    with gzip.open(path, "rt") as f:
        for ln, line in enumerate(f):
            if line.strip():
                r = json.loads(line)
                r["_src"], r["_line"], r["_tmax"] = src, ln, TIME_LIMIT_S
                rows.append(r)
    return rows


def num(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return int(v) if float(v) == int(v) else v


def plan_actions(row):
    """Replay a result path with the search model and return actions with per-action distances."""
    from psrp.game_state import GameState
    from psrp.problem_loader import load_instance
    p = A.problem_path(row["set"], row["grid"], row["yor"], row["pid"])
    gw, gh, blocks, yard = load_instance(str(p))
    s = GameState(blocks, gw, gh, transporter=A.tp_value(row["tp"]), temp_retrieve=bool(row.get("tr", True)),
                  ti_enabled=True, yard=yard, access=row.get("access", "exit"))
    cur = list(range(len(blocks)))
    acts = []
    for bi, nx, ny in row["path"]:
        k = cur.index(int(bi))
        s2, err = A.apply_move(s, k, int(nx), int(ny))
        if err:
            raise RuntimeError(f"replay failed: {row['grid']} {row['yor']} {row['pid']} {row['tp']} {row['algo']}: {err}")
        d = int(s2.total_distance - s.total_distance)
        if int(nx) == -1:
            acts.append({"block": int(bi), "tr": True, "d": d})
            cur.pop(k)
        else:
            acts.append({"block": int(bi), "to": [int(nx), int(ny)], "d": d})
        s = s2
    assert s.is_solved() and s.move_count == row["moves"] and s.total_distance == row["dist"], row["pid"]
    return acts


def run_level(row, tp):
    if row is None:
        return ""
    if row.get("_run_tp"):
        return row["_run_tp"]
    rf = row.get("reused_from")
    return str(rf.get("tp") if isinstance(rf, dict) else rf) if rf is not None else tp


def outcome(row, reference):
    if row is None:
        return "not_run"
    cat = A.normalize_status(row.get("status"))
    if cat == "solved":
        if not reference and (row.get("solve_s") or 0) > TIME_LIMIT_S:
            return "solved_after_limit"
        return "solved"
    return {"time": "time_limit", "memory": "memory_cap"}.get(cat, cat)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["dev", "test"], required=True)
    ap.add_argument("--out_dir", default=None, help="default: reference/<set>")
    a = ap.parse_args()
    res = ROOT / "results" / a.set
    out = Path(a.out_dir) if a.out_dir else ROOT / "reference" / a.set
    main_rows, _ = A.dedupe(read_rows(res / "baseline_runs.jsonl.gz", 0))
    ref_raw, _ = A.dedupe(read_rows(res / "reference_runs.jsonl.gz", 1))
    aliases = A.reuse_aliases(main_rows)
    ref_rows = [dict(r, algo=str(r["algo"]) + A.REF_SUFFIX) for r in ref_raw]
    for r in list(ref_rows):
        for tp in aliases.get((r.get("set"), r.get("grid"), str(r.get("yor")), r.get("pid"), str(r.get("tp"))), ()):
            ref_rows.append(dict(r, tp=tp, _run_tp=str(r["tp"])))
    D = A.to_frame(main_rows, M)
    D = D[D["rep"] == 0]
    ref = A.reference_tables(A.pd.concat([D, A.to_frame(ref_rows, M)], ignore_index=True))
    strata = A.strata_map(D)
    by_key = {}
    for r in main_rows + ref_rows:
        if int(r.get("rep", 0) or 0) == 0:
            by_key[((r["set"], r["grid"], str(r["yor"]), r["pid"]), str(r["tp"]), bool(r.get("tr", True)), r["algo"])] = r
    levels = sorted({(inst, tp) for (inst, tp, tr, algo) in by_key if algo == "astar" and tr})
    out.mkdir(parents=True, exist_ok=True)
    sha = {}
    n_plans = 0
    counts = {}
    with open(out / "reference_solutions.csv", "w", newline="") as fc, \
            open(out / "plans.jsonl.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as fp:
        w = csv.DictWriter(fc, fieldnames=COLUMNS)
        w.writeheader()
        for inst, tp in sorted(levels, key=lambda t: (t[0][0], t[0][1], float(t[0][2]), t[0][3],
                                                      float("inf") if t[1] == "inf" else -float(t[1]))):
            s_, g, y, pid = inst
            e = ref[(inst, tp, True)]
            base = by_key.get((inst, tp, True, "astar"))
            refr = by_key.get((inst, tp, True, "astar" + A.REF_SUFFIX))
            path = A.problem_path(s_, g, y, pid)
            if path not in sha:
                sha[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            optimal = not math.isnan(e["C"])
            b_out, r_out = outcome(base, False), outcome(refr, True)
            decider = base if b_out in ("solved", "solved_after_limit") else refr
            plan_id = f"{s_}/{g}/YOR{y}/{pid}/{tp}"
            row = {"set": s_, "grid": g, "yor": y, "id": pid, "instance_sha256": sha[path], "tp": tp,
                   "stratum": {"S4+": "open_300s"}.get(strata.get(inst), strata.get(inst, "")),
                   "certificate": "optimal" if optimal else "open",
                   "decided_by": "baseline" if decider is base else ("reference" if refr is not None else ""),
                   "run_level": run_level(decider, tp),
                   "astar_baseline_outcome": b_out, "reference_outcome": r_out, "code_version": VERSION}
            if optimal:
                row.update(J_opt=num(e["C"]), K_opt=num(e["K"]), D_opt=num(e["C"] - M * e["K"]))
            lb_src_row = by_key.get((inst, tp, True, e["LB_src"])) if e["LB_src"] else None
            row.update(lb=num(e["LB"]), lb_source=METHOD.get(e["LB_src"], e["LB_src"] or ""),
                       lb_expansions=num(lb_src_row.get("nodes")) if lb_src_row and not optimal else "")
            if decider is not None:
                row.update(expansions=num(decider.get("nodes")), generated=num(decider.get("generated")),
                           h_evals=num(decider.get("hd_calls")), reinsertions=num(decider.get("requeued")),
                           peak_rss_mb=num(decider.get("peak_rss_mb")),
                           mem_cap_gib=num(decider.get("mem_gb", BASELINE_MEM_GIB)))
            if not math.isnan(e["UB"]):
                src = e["C_src"] if optimal else e["UB_src"]
                ub_row = by_key[(inst, tp, True, src)]
                assert not optimal or abs(ub_row["J"] - e["C"]) < 1e-9
                plan = {"format": "psrp-plan/1", "plan_id": plan_id, "set": s_, "grid": g, "yor": y, "id": pid,
                        "instance_sha256": sha[path], "tp": tp, "tr": True, "access": ub_row.get("access", "last"),
                        "method": METHOD.get(src, src), "actions": plan_actions(ub_row),
                        "K": int(ub_row["moves"]), "D": int(ub_row["dist"]), "J": int(ub_row["J"]),
                        "claim": "optimal" if optimal else "feasible"}
                fp.write((json.dumps(plan) + "\n").encode())
                n_plans += 1
                row.update(plan_J=plan["J"], plan_K=plan["K"], plan_D=plan["D"], plan_method=plan["method"],
                           plan_id=plan_id)
                if not optimal:
                    row["move_certified"] = int(math.floor(e["LB"] / M)) == plan["K"]
            w.writerow(row)
            c = counts.setdefault(tp, {"instances": 0, "optimal": 0, "open": 0, "with_plan": 0})
            c["instances"] += 1
            c["optimal" if optimal else "open"] += 1
            c["with_plan"] += not math.isnan(e["UB"])
    print(json.dumps({"set": a.set, "levels": counts, "plans": n_plans}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Extract the residual h* - h at states along A* optimal plans (also a lower bound at the root of unsolved instances).

Input: one or more results.jsonl from psrp/runner.py (`--in`); A* rows need a stored path (`--save_path`).
Output: `--out` (default <first input folder>/h_residuals.jsonl), one record per state, plus a .meta.json.
Records feed `psrp.analysis --residuals`. Problem files are only read.

    python -m psrp.h_residuals --in results/<run>/results.jsonl --set dev --out results/<run>_residuals/h_residuals.jsonl

Row selection: algo = --algo (default astar), tp in --tps (default inf), TR on, rep 0; last row wins per key.
Solved A* row -> kind "path": replay the stored plan; for each state s_i before the goal,
  h*(s_i) = C* - g_i (suffix of an optimal plan), residual = h*(s_i) - h(s_i) >= 0 (admissibility; else flagged).
  The goal state is only checked (h = 0, C* - g = 0, solved, K/D/J/TR counts match the row).
Unsolved valid A* row -> kind "root_lb": residual lower bound LB - h(s_0), LB as in analysis.reference_tables.
Residuals are quantized in units of M: report the fraction with residual >= 1 move and the floor(r/M) histogram.
Exit code 1 on replay errors, check mismatches or admissibility violations (outputs are still written).
`--set test` needs `--allow_test`. `--jobs` worker processes.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from psrp import analysis as S  # noqa: E402

EPS = 1e-6
DEFAULT_NAME = "h_residuals.jsonl"
SETS = ("dev", "test")
KIND_ORDER = {"path": 0, "root_lb": 1}


def residual_moves(r, M):
    """floor(r / M), same rounding as analysis.residual_summary (1e-9 tolerance)."""
    return int(math.floor((r + 1e-9) / M))


# Plan replay
def replay_states(set_name, grid, yor, pid, tp, tr, path, file_sha=None, access="exit"):
    """Instance file + stored plan -> (states [s_0 .. s_K], error string or None, (W, H)).
    Same rules as analysis.replay_path; file_sha (first 16 hex of sha256), if given, is checked."""
    from psrp.game_state import GameState
    from psrp.problem_loader import load_instance
    p = S.problem_path(set_name, grid, yor, pid)
    with open(p, "rb") as f:
        raw = f.read()
    if file_sha and hashlib.sha256(raw).hexdigest()[:16] != file_sha:
        return [], "sha_mismatch", None
    # On general yards the states carry the yard and h_d follows it.
    gw, gh, blocks, yard = load_instance(str(p))
    s = GameState(blocks, gw, gh, transporter=S.tp_value(tp), temp_retrieve=bool(tr), ti_enabled=True,
                  move_type="Initial", yard=yard, access=access)
    states = [s]
    cur = list(range(len(blocks)))          # current list position -> initial block index
    for step in path or []:
        bi, nx, ny = int(step[0]), int(step[1]), int(step[2])
        if bi not in cur:
            return states, "block_gone", (gw, gh)
        k = cur.index(bi)
        s2, err = S.apply_move(s, k, nx, ny)
        if err:
            return states, err, (gw, gh)
        if nx == -1:
            cur.pop(k)
        s = s2
        states.append(s)
    return states, None, (gw, gh)


def make_h(gw, gh, M):
    """Same h as the search: SearchSolver(M, hd_impl="dom")._h (0 at the goal, else h_d)."""
    from psrp.solver import SearchSolver
    solver = SearchSolver(gw, gh, M=M, hd_impl="dom")
    return lambda s: float(solver._h(s))


# One task (one instance)
BASE_FIELDS = ("set", "grid", "yor", "pid", "tp", "tr", "algo", "M", "file_sha")


def process_task(task):
    """Task -> (records, info); info: error (None if fine), n_records, n_violation, goal_ok."""
    base = {k: task[k] for k in BASE_FIELDS}
    access = task.get("access", "exit")
    if access != "exit":                     # exit-rule records keep the plain fields
        base["access"] = access
    M = float(task["M"])
    if task["kind"] == "root_lb":
        states, err, dims = replay_states(task["set"], task["grid"], task["yor"], task["pid"], task["tp"],
                                          task["tr"], [], task.get("file_sha"), access)
        if err:
            return [], {"error": f"load:{err}", "n_records": 0, "n_violation": 0, "goal_ok": None}
        h = make_h(dims[0], dims[1], M)(states[0])
        r = float(task["lb"]) - h
        rec = dict(base, kind="root_lb", i=0, is_root=True, bound=True, status=task.get("status"), h=h,
                   lb=float(task["lb"]), lb_src=task.get("lb_src"), residual=r, residual_moves=residual_moves(r, M))
        return [rec], {"error": None, "n_records": 1, "n_violation": 0, "goal_ok": None}

    path = task.get("path")
    if path is None:
        return [], {"error": "no_path (row run without runner --save_path)", "n_records": 0, "n_violation": 0,
                    "goal_ok": None}
    states, err, dims = replay_states(task["set"], task["grid"], task["yor"], task["pid"], task["tp"], task["tr"],
                                      path, task.get("file_sha"), access)
    if err:
        return [], {"error": f"replay:{err}", "n_records": 0, "n_violation": 0, "goal_ok": None}
    C = float(task["C_star"])
    goal = states[-1]
    problems = []
    if not goal.is_solved():
        problems.append("not_solved_at_end")
    if goal.move_count != task.get("moves") or goal.total_distance != task.get("dist"):
        problems.append(f"KD replay ({goal.move_count},{goal.total_distance}) vs row ({task.get('moves')},"
                        f"{task.get('dist')})")
    g_goal = M * goal.move_count + goal.total_distance
    if abs(g_goal - C) > EPS:
        problems.append(f"C*-g(goal) = {C - g_goal:g} != 0")
    n_tr = sum(1 for s in states if s.move_type == "TR")
    if task.get("n_tr") is not None and n_tr != task["n_tr"]:
        problems.append(f"n_tr replay {n_tr} vs row {task['n_tr']}")
    if task.get("ref_C") is not None and abs(float(task["ref_C"]) - C) > EPS:
        problems.append(f"C* (A*-family minimum {task['ref_C']:g}) != row J {C:g}")
    h_of = make_h(dims[0], dims[1], M)
    hs = [h_of(s) for s in states]
    goal_ok = goal.is_solved() and abs(hs[-1]) <= EPS and abs(g_goal - C) <= EPS
    if abs(hs[-1]) > EPS:
        problems.append(f"h(goal) = {hs[-1]:g} != 0")
    recs, n_viol = [], 0
    for i, s in enumerate(states[:-1]):
        g = M * s.move_count + s.total_distance
        h_star = C - g
        r = h_star - hs[i]
        adm = r >= -EPS
        n_viol += int(not adm)
        if h_star < -EPS:
            problems.append(f"h*(s_{i}) = {h_star:g} < 0")
        recs.append(dict(base, kind="path", i=i, is_root=(i == 0), n_steps=len(path), g=g, g_moves=s.move_count,
                         g_dist=s.total_distance, C_star=C, h=hs[i], h_star=h_star, residual=r,
                         residual_moves=residual_moves(r, M), K_rem=goal.move_count - s.move_count,
                         move_type=s.move_type, admissible=bool(adm)))
    return recs, {"error": "; ".join(problems) or None, "n_records": len(recs), "n_violation": n_viol,
                  "goal_ok": bool(goal_ok)}


def _task_key(t):
    return [t["set"], t["grid"], t["yor"], t["pid"], t["algo"], t["tp"], t["kind"]]


def _work(task):
    t0 = time.perf_counter()
    try:
        recs, info = process_task(task)
    except Exception as e:      # one failing instance must not stop the run; counted as an error
        recs, info = [], {"error": f"exception {type(e).__name__}: {e}", "n_records": 0, "n_violation": 0,
                          "goal_ok": None}
    info["key"] = _task_key(task)
    info["kind"] = task["kind"]
    info["seconds"] = round(time.perf_counter() - t0, 4)
    return recs, info


# Task list
def _py(v):
    """numpy scalar -> Python value (for JSON)."""
    return v.item() if hasattr(v, "item") else v


def build_tasks(D, kept, ref, algo, tps):
    """analysis frame D (indexed like kept) -> (tasks, skipped {invalid, no_lb}, number of selected rows)."""
    sel = D[(D["algo"] == algo) & D["tp"].isin(tps) & D["tr"] & (D["rep"] == 0)]
    tasks, skipped = [], {"invalid": [], "no_lb": []}
    for ix, r in sel.iterrows():
        row = kept[ix]
        base = {"set": str(r["set"]), "grid": str(r["grid"]), "yor": str(r["yor"]), "pid": _py(r["pid"]),
                "tp": str(r["tp"]), "tr": bool(r["tr"]), "algo": str(r["algo"]), "M": float(r["M"]),
                "file_sha": row.get("file_sha")}
        if row.get("access", "exit") != "exit":      # access rule, used for replay
            base["access"] = row["access"]
        key = [base["grid"], base["yor"], base["pid"], base["tp"], row.get("status")]
        e = ref.get((r["inst"], r["tp"], r["tr"]), {})
        if r["cat"] == "solved":
            ref_C = e.get("C")
            tasks.append(dict(base, kind="path", path=row.get("path"), C_star=float(row["J"]), moves=row.get("moves"),
                              dist=row.get("dist"), n_tr=row.get("n_tr"),
                              ref_C=float(ref_C) if ref_C is not None and math.isfinite(ref_C) else None))
        elif r["cat"] == "invalid":
            skipped["invalid"].append(key)
        else:
            lb = e.get("LB")
            if lb is None or not math.isfinite(lb):
                skipped["no_lb"].append(key)
            else:
                tasks.append(dict(base, kind="root_lb", status=row.get("status"), lb=float(lb), lb_src=e.get("LB_src")))
    return tasks, skipped, len(sel)


def _sort_key(rec):
    g = S.GRIDS.index(rec["grid"]) if rec["grid"] in S.GRIDS else 99
    return (g, rec["grid"], float(rec["yor"]), rec["pid"], S.tp_value(rec["tp"]), KIND_ORDER.get(rec["kind"], 9),
            rec["i"])


def _git(args):
    try:
        return subprocess.run(["git"] + args, cwd=S.ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def check_out_path(out):
    """Refuse output directly under the repo root or CWD, or inside the instance folder."""
    out = Path(out).resolve()
    roots = {S.ROOT.resolve(), ROOT.resolve(), Path.cwd().resolve()}
    if out.parent in roots:
        sys.exit(f"--out is directly under the repo root or CWD: {out}; use a subfolder such as results/<run>/")
    for base in (S.ROOT.resolve(), ROOT.resolve()):
        for d in ("instances",):
            q = (base / d).resolve()
            if out == q or q in out.parents:
                sys.exit(f"--out is inside the instance folder: {out} (instance files are read-only)")
    return out


def summarize(recs, M, smap):
    """Short summary for console and meta (ALL x stratum x kind); no medians."""
    df = S.residual_summary(recs, M, smap)
    if df is None or not len(df):
        return []
    df = df[df["domain"] == "ALL"]
    cols = ["kind", "stratum", "n", "n_resid_ge_1move", "frac_resid_ge_1move", "u0", "u1", "u2", "u3", "u_ge4",
            "u_negative", "n_admissibility_violation"]
    return [{c: _py(r[c]) for c in cols} for _, r in df.iterrows()]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inputs", nargs="+", required=True, help="runner results.jsonl (one or more)")
    ap.add_argument("--set", required=True, choices=SETS, help="set of the input rows (instance location); must match the rows")
    ap.add_argument("--allow_test", action="store_true", help="required for --set test")
    ap.add_argument("--out", default=None, help=f"output JSONL (default <first input folder>/{DEFAULT_NAME})")
    ap.add_argument("--algo", default="astar", help="A*-family algorithm providing optimal plans (default astar)")
    ap.add_argument("--tps", default="inf", help="comma list (default inf)")
    ap.add_argument("--jobs", type=int, default=4, help="worker processes (default 4; 1 = single process)")
    ap.add_argument("--M", type=float, default=None, help="M to use when rows have none (default 10000)")
    ap.add_argument("--access", default=None, choices=["exit", "last"],
                    help="expected access rule of the input rows; refused if different. Replay always uses the row access")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    if args.set == "test" and not args.allow_test:
        sys.exit("--set test requires --allow_test.")
    if not S.is_optimal_algo(args.algo) or S.expected_hd_impl(args.algo) is None:
        sys.exit(f"--algo must be an A*-family algorithm using h_d (optimal plans give h*): {args.algo}")
    out = check_out_path(args.out or (Path(args.inputs[0]).resolve().parent / DEFAULT_NAME))
    tps = [t.strip() for t in args.tps.split(",") if t.strip()]

    raw, infos, bad = S.load_inputs(args.inputs)
    if bad:
        sys.exit(f"failed to parse {len(bad)} input JSON lines (e.g. {bad[0]}); fix input integrity first")
    accesses = sorted({r.get("access", "exit") for r in raw})
    if len(accesses) > 1 or (args.access is not None and accesses and accesses != [args.access]):
        sys.exit(f"access rule of the input rows {accesses} is not unique or differs from --access {args.access}")
    kept, dup = S.dedupe(raw)
    D = S.to_frame(kept, args.M or S.DEFAULT_M)
    if D.empty:
        sys.exit("no rows in the input")
    sets = sorted({str(x) for x in D["set"].unique()})
    if sets != [args.set]:
        sys.exit(f"set of the input rows {sets} differs from --set {args.set}")
    smap = S.strata_map(D)
    ref = S.reference_tables(D, lb_use_invalid=False)
    tasks, skipped, n_sel = build_tasks(D, kept, ref, args.algo, tps)
    if not tasks:
        sys.exit(f"no {args.algo} rows selected (tps {tps}, TR on, rep 0)")
    Ms = sorted({t["M"] for t in tasks})
    if len(Ms) != 1:
        sys.exit(f"selected rows do not share one M: {Ms}")
    M = Ms[0]
    n_path_tasks = sum(t["kind"] == "path" for t in tasks)
    print(f"[h_residuals] selected rows {n_sel} ({args.algo}, tp {tps}): solved {n_path_tasks}, unsolved LB {len(tasks) - n_path_tasks}, "
          f"invalid skipped {len(skipped['invalid'])}, no LB {len(skipped['no_lb'])}; workers {args.jobs} -> {out}",
          flush=True)

    jobs = max(1, min(args.jobs, len(os.sched_getaffinity(0)), len(tasks)))
    results = []
    if jobs == 1:
        results = [_work(t) for t in tasks]
    else:
        with get_context("fork").Pool(jobs) as pool:
            results = list(pool.imap_unordered(_work, tasks, chunksize=4))
    recs = sorted((r for rs, _ in results for r in rs), key=_sort_key)
    infos_t = [i for _, i in results]
    errors = [{"key": i["key"], "error": i["error"]} for i in infos_t if i["error"]]
    viols = [{k: r[k] for k in ("grid", "yor", "pid", "tp", "i", "h", "h_star", "residual")}
             for r in recs if r["kind"] == "path" and not r["admissible"]]
    goal = [i["goal_ok"] for i in infos_t if i["kind"] == "path" and i["goal_ok"] is not None]

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)

    summary = summarize(recs, M, smap)
    n_by_kind = {k: sum(r["kind"] == k for r in recs) for k in KIND_ORDER}
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "command": " ".join([sys.executable, "-m", "psrp.h_residuals"] +
                            (argv if argv is not None else sys.argv[1:])),
        "git": _git(["rev-parse", "HEAD"]),
        "git_dirty": _git(["status", "--porcelain", "--", "psrp/h_residuals.py", "psrp/analysis.py",
                           "psrp"]),
        "args": vars(args), "M": M, "tps": tps, "jobs": jobs,
        "inputs": [{k: x[k] for k in ("path", "sha256", "n_rows")} for x in infos],
        "duplicates": {k: v for k, v in dup.items() if k != "examples"},
        "h": {"impl": "SearchSolver(M, hd_impl='dom')._h", "goal": 0.0, "ti_enabled": True},
        "lb": "analysis.reference_tables(lb_use_invalid=False): max over valid rep-0 A*/WA* rows of lb_raw/W_a "
              "(or C* of another A*-family row); GBFS/MBP-R not used",
        "n_selected_rows": n_sel, "n_path_problems": n_path_tasks, "n_root_lb_problems": len(tasks) - n_path_tasks,
        "n_records": len(recs), "n_records_by_kind": n_by_kind,
        "skipped_invalid": skipped["invalid"], "skipped_no_lb": skipped["no_lb"],
        "n_goal_checked": len(goal), "n_goal_ok": int(sum(goal)),
        "n_errors": len(errors), "errors": errors[:50],
        "n_admissibility_violation": len(viols), "violations": viols[:50],
        "summary_all": summary,
        "output": {"path": str(out), "sha256": S._sha256(out)},
        "seconds": round(time.time() - t_start, 1),
    }
    meta_path = out.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False, default=str)

    for s in summary:
        if s["stratum"] == "all" or s["kind"] == "root":
            print(f"[h_residuals]   {s['kind']:8s} {s['stratum']:4s} n {s['n']:6d}  >= 1 move {s['n_resid_ge_1move']:6d} "
                  f"({100 * s['frac_resid_ge_1move']:5.1f}%)  0/1/2/3/≥4 = {s['u0']}/{s['u1']}/{s['u2']}/{s['u3']}/"
                  f"{s['u_ge4']}  negative {s['u_negative']}  violations {s['n_admissibility_violation']}", flush=True)
    print(f"[h_residuals] records {len(recs)} (path {n_by_kind['path']}, root_lb {n_by_kind['root_lb']}), goal checks "
          f"{int(sum(goal))}/{len(goal)}, errors {len(errors)}, admissibility violations {len(viols)}, {meta['seconds']} s -> {out}",
          flush=True)
    for e in errors[:10]:
        print(f"[h_residuals]   error {e['key']}: {e['error']}", file=sys.stderr)
    for v in viols[:10]:
        print(f"[h_residuals]   admissibility violation {v}", file=sys.stderr)
    return 1 if (errors or viols) else 0


if __name__ == "__main__":
    sys.exit(main())

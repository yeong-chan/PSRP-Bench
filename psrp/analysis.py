"""Statistics for a run of the PSRP benchmark runner.

Reads one or more results.jsonl files (--in) and writes CSV tables, summary.md and metadata.json to --out_dir.
Covers solve rates (Wilson), paired tests (exact McNemar, Wilcoxon, bootstrap) with Holm correction, effort strata,
reference-run certificates, an integrity audit with plan replay, and a heuristic-residual helper.

    python -m psrp.analysis --in results/<run>/results.jsonl --out_dir <dir>
"""
import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import warnings
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GRIDS = ["10X10", "15X10", "20X10"]
YORS = ["0.3", "0.5", "0.7"]
DEFAULT_M = 10000.0
DEFAULT_SEED = 20261015
DEFAULT_N_BOOT = 10000
DEFAULT_BUDGETS = [10, 100, 1000, 10000, 100000]
K_MAX_OPTIMAL = 50          # K* <= 50 implies D < M, so J-optimal = lexicographically optimal
EPS = 1e-6

# -- Status normalization --
TIME_STATUSES = frozenset({"time_limit", "hd_timeout", "root_hd_timeout"})
MEM_STATUSES = frozenset({"mem_limit"})
INVALID_STATUSES = frozenset({"mem_pressure", "hard_timeout", "memory_error"})   # + crashed_*, None
RULE_STATUSES = frozenset({"stuck_no_space", "stuck_no_move", "no_route", "target_not_out"})
INFEASIBLE_STATUSES = frozenset({"infeasible", "exhausted"})
CATEGORIES = ["solved", "time", "memory", "rule_failure", "infeasible", "other", "invalid"]


def normalize_status(status):
    """Map a runner status to a category in CATEGORIES. Invalid rows are rerun, not counted as failures."""
    if status is None:
        return "invalid"
    s = str(status)
    if s == "solved":
        return "solved"
    if s in INVALID_STATUSES or s.startswith("crashed_"):
        return "invalid"
    if s in TIME_STATUSES:
        return "time"
    if s in MEM_STATUSES:
        return "memory"
    if s in RULE_STATUSES:
        return "rule_failure"
    if s in INFEASIBLE_STATUSES:
        return "infeasible"
    return "other"


# -- Algorithm names --
def algo_base(algo):
    """Name without the _lg suffix (legacy Dijkstra h_d)."""
    return algo[:-3] if algo.endswith("_lg") else algo


def is_optimal_algo(algo):
    """True for A* variants (astar*, with or without _lg); their solutions are optimal."""
    return algo_base(algo).startswith("astar")


def weight_of(algo):
    """Weight W_a with C* >= lb_raw / W_a: 1 for A* variants, X for wa_X, else None (GBFS is not used)."""
    b = algo_base(algo)
    if b.startswith("astar"):
        return 1.0
    if b.startswith("wa_"):
        try:
            return float(b[3:])
        except ValueError:
            return None
    return None


def uses_hd(algo):
    return algo != "mbpr" and algo_base(algo) not in ("astar_h0", "astar_zero")


def expected_hd_impl(algo):
    if not uses_hd(algo):
        return None
    return "legacy" if algo.endswith("_lg") else "dom"


def tp_value(tp):
    return float("inf") if str(tp) in ("inf", "∞") else float(tp)


def arm_of(algo, tp, tr=True):
    return f"{algo}@{tp}" + ("" if tr else "#noTR")


def split_arm(arm):
    a, _, rest = arm.partition("@")
    tp, _, tr = rest.partition("#")
    return a, tp, tr != "noTR"


def domain_sort_key(d):
    g, _, y = d.partition("/")
    return (GRIDS.index(g) if g in GRIDS else 99, g, float(y) if y.replace(".", "", 1).isdigit() else 99)


# -- Strata --
STRATA_BOUNDS = [("S1", 0, 5), ("S2", 6, 50), ("S3", 51, 500), ("S4", 501, float("inf"))]
STRATUM_ORDER = ["S1", "S2", "S3", "S4", "S4+"]


def stratum_of(cat, nodes):
    """Stratum label of one A* row."""
    if cat == "invalid":
        return "INV"
    if cat != "solved":
        return "S4+"
    n = float(nodes)
    for lab, lo, hi in STRATA_BOUNDS:
        if lo <= n <= hi:
            return lab
    return "S4"


# -- Basic statistics --
Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k/n; (nan, nan) if n = 0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k <= 0 else max(0.0, centre - half)
    hi = 1.0 if k >= n else min(1.0, centre + half)
    return (lo, hi)


def mcnemar_exact(b, c):
    """Exact two-sided McNemar test; b = only contender solved, c = only baseline solved; Bin(b + c, 1/2)."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * sps.binom.cdf(min(b, c), n, 0.5)))


def holm(pvals):
    """Holm step-down correction. NaNs are left out of the family and stay NaN. Returns adjusted p in input order."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="mergesort")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def wilcoxon_signed(d):
    """Two-sided Wilcoxon signed-rank test, zero differences dropped. Returns (p, number of nonzero differences); p = 1 if all are zero."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
    p = float(res.pvalue)
    return (1.0 if not np.isfinite(p) else p), int(len(d))


def _rng(seed, key):
    return np.random.default_rng([int(seed), zlib.crc32(key.encode("utf-8"))])


def bootstrap(data, stat_fns, n_boot, rng, max_elems=4_000_000):
    """Paired bootstrap over instances; rows of data (n,) or (n, k) are resampled jointly.
        stat_fns maps name -> f(samples (b, n[, k])) -> (b,). Returns {name: (n_boot,) array}; runs in chunks to save memory.
    """
    data = np.asarray(data, dtype=float)
    n = data.shape[0]
    out = {k: [] for k in stat_fns}
    if n == 0 or n_boot <= 0:
        return {k: np.array([]) for k in stat_fns}
    width = data.shape[1] if data.ndim == 2 else 1
    chunk = max(1, min(n_boot, max_elems // max(1, n * width)))
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n), dtype=np.int64)
        sample = data[idx]
        for k, f in stat_fns.items():
            out[k].append(f(sample))
        done += b
    return {k: np.concatenate(v) for k, v in out.items()}


def pct_ci(boot, alpha=0.05):
    if boot is None or len(boot) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


# -- Metrics --
EFFORT_METRICS = ("nodes", "hd_calls", "elapsed_s", "generated", "requeued", "hd_time", "peak_rss_mb")
QUALITY_METRICS = ("J", "moves", "dist")
DESCRIPTIVE_METRICS = ("J", "moves", "nodes", "hd_calls", "elapsed_s")


def metric_kind(metric):
    if metric == "solved":
        return "solve"
    if metric in QUALITY_METRICS:
        return "quality"
    return "effort"


def metric_stats(c, b, metric, n_boot, rng, alpha=0.05):
    """Test, effect and bootstrap interval of one metric over commonly solved instances (c = contender, b = baseline, same order)."""
    c = np.asarray(c, dtype=float)
    b = np.asarray(b, dtype=float)
    kind = metric_kind(metric)
    rec = {"metric": metric, "n_common": int(len(c))}
    if kind == "effort":
        pos = (c > 0) & (b > 0)
        rec["n_zero_excluded"] = int((~pos).sum())
        c, b = c[pos], b[pos]
        rec["n_used"] = int(len(c))
        if len(c) == 0:
            return rec
        lr = np.log(c / b)
        p, nnz = wilcoxon_signed(lr)
        boots = bootstrap(lr, {"med": lambda s: np.median(s, axis=1), "mean": lambda s: s.mean(axis=1)}, n_boot, rng)
        lo, hi = pct_ci(boots["med"], alpha)
        lo2, hi2 = pct_ci(boots["mean"], alpha)
        rec.update({"test": "wilcoxon_logratio", "p": p, "n_nonzero": nnz,
                    "win": int((lr < 0).sum()), "tie": int((lr == 0).sum()), "loss": int((lr > 0).sum()),
                    "est_name": "median_ratio", "est": float(np.exp(np.median(lr))),
                    "lo": float(np.exp(lo)), "hi": float(np.exp(hi)),
                    "est2_name": "geomean_ratio", "est2": float(np.exp(lr.mean())),
                    "lo2": float(np.exp(lo2)), "hi2": float(np.exp(hi2)),
                    "mean_c": float(c.mean()), "mean_b": float(b.mean())})
        return rec
    # quality: difference
    rec["n_used"] = int(len(c))
    if len(c) == 0:
        return rec
    d = c - b
    p, nnz = wilcoxon_signed(d)
    fns = {"mean": lambda s: s[..., 0].mean(axis=1)}
    data = d
    if metric == "J":
        rel = np.where(b > 0, d / np.where(b > 0, b, 1.0), 0.0)
        data = np.column_stack([d, rel])
        fns = {"mean": lambda s: s[..., 0].mean(axis=1), "rel": lambda s: s[..., 1].mean(axis=1)}
    else:
        data = d.reshape(-1, 1)
    boots = bootstrap(data, fns, n_boot, rng)
    lo, hi = pct_ci(boots["mean"], alpha)
    rec.update({"test": "wilcoxon_diff", "p": p, "n_nonzero": nnz,
                "win": int((d < 0).sum()), "tie": int((d == 0).sum()), "loss": int((d > 0).sum()),
                "est_name": "mean_diff", "est": float(d.mean()), "lo": lo, "hi": hi,
                "mean_c": float(c.mean()), "mean_b": float(b.mean())})
    if metric == "J":
        lo2, hi2 = pct_ci(boots["rel"], alpha)
        rec.update({"est2_name": "mean_rel_diff", "est2": float(data[:, 1].mean()), "lo2": lo2, "hi2": hi2})
    return rec


# -- Input --
NUMERIC_FIELDS = ("moves", "dist", "J", "nodes", "hd_calls", "generated", "requeued", "hd_time", "lb_raw",
                  "elapsed_s", "solve_s", "peak_rss_mb", "M", "n_tr")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_metas(res_path):
    metas = []
    for mp in sorted(glob.glob(str(Path(res_path).parent / "meta_*.json"))):
        try:
            metas.append((mp, json.load(open(mp))))
        except (OSError, ValueError):
            metas.append((mp, None))
    name = Path(res_path).name
    side = Path(res_path).parent / (name.split(".jsonl")[0] + ".meta.json")
    if side.exists():
        for i, m in enumerate(json.loads(side.read_text())["runs"]):
            metas.append((f"{side}#{i}", m))
    return metas


def open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def input_tmax(metas, default=300.0):
    vals = sorted({float(m["args"]["max_time"]) for _, m in metas if m and m.get("args", {}).get("max_time")})
    return (max(vals) if vals else default), vals


def input_checkpoints(metas):
    out = set()
    for _, m in metas:
        if m and m.get("args", {}).get("checkpoints"):
            out |= {float(c) for c in str(m["args"]["checkpoints"]).split(",") if c.strip()}
    return out


def load_inputs(paths):
    """results.jsonl files -> (rows, input infos, parse failures). Rows get _src (input index), _line and _tmax."""
    rows, infos, bad = [], [], []
    for fi, p in enumerate(paths):
        metas = load_metas(p)
        tmax, tmax_vals = input_tmax(metas)
        n = 0
        with open_text(p) as f:
            for ln, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError as e:
                    bad.append({"file": str(p), "line": ln + 1, "error": str(e)[:200]})
                    continue
                r["_src"], r["_line"], r["_tmax"] = fi, ln, tmax
                rows.append(r)
                n += 1
        infos.append({"path": str(Path(p).resolve()), "sha256": _sha256(p), "n_rows": n, "tmax": tmax,
                      "tmax_values": tmax_vals, "checkpoints": sorted(input_checkpoints(metas)),
                      "metas": [{"path": mp, "git": (m or {}).get("git"), "git_dirty": (m or {}).get("git_dirty"),
                                 "started": (m or {}).get("started"), "args": (m or {}).get("args"),
                                 "repeat": (m or {}).get("repeat", 1), "pids_file": (m or {}).get("pids_file"),
                                 "layout": (m or {}).get("layout"), "k": (m or {}).get("k")}
                                for mp, m in metas]})
    return rows, infos, bad


def row_key(r):
    return (r.get("set"), r.get("grid"), str(r.get("yor")), r.get("pid"), r.get("algo"), str(r.get("tp")),
            bool(r.get("tr", True)), int(r.get("rep", 0) or 0))


def dedupe(rows):
    """Keep only the last row of each key. Returns (rows, duplicate info)."""
    groups = defaultdict(list)
    for r in rows:
        groups[row_key(r)].append(r)
    kept, dup = [], {"n_keys_dup": 0, "n_rerun_of_invalid": 0, "n_conflicting_valid": 0, "n_identical": 0,
                     "examples": []}
    for k, g in groups.items():
        kept.append(g[-1])
        if len(g) > 1:
            dup["n_keys_dup"] += 1
            earlier_cats = [normalize_status(x.get("status")) for x in g[:-1]]
            last_cat = normalize_status(g[-1].get("status"))
            valid_n = sum(c != "invalid" for c in earlier_cats) + (last_cat != "invalid")
            same = all(_core_sig(x) == _core_sig(g[-1]) for x in g[:-1])
            if same:
                dup["n_identical"] += 1
            elif all(c == "invalid" for c in earlier_cats):
                dup["n_rerun_of_invalid"] += 1
            elif valid_n >= 2:
                dup["n_conflicting_valid"] += 1
                if len(dup["examples"]) < 10:
                    dup["examples"].append({"key": list(k), "statuses": [x.get("status") for x in g]})
    return kept, dup


def _core_sig(r):
    return (r.get("status"), r.get("J"), r.get("nodes"), r.get("file_sha"))


def to_frame(rows, M_default=DEFAULT_M):
    recs = []
    for r in rows:
        algo = r.get("algo")
        tp = str(r.get("tp"))
        tr = bool(r.get("tr", True))
        cat = normalize_status(r.get("status"))
        rec = {"set": r.get("set"), "grid": r.get("grid"), "yor": str(r.get("yor")), "pid": r.get("pid"),
               "algo": algo, "tp": tp, "tr": tr, "rep": int(r.get("rep", 0) or 0), "status": r.get("status"),
               "cat": cat, "arm": arm_of(algo, tp, tr), "domain": f"{r.get('grid')}/{r.get('yor')}",
               "hd_impl": r.get("hd_impl", "__absent__"), "file_sha": r.get("file_sha"),
               "has_path": r.get("path") is not None, "_src": r["_src"], "_tmax": r["_tmax"],
               "reused": r.get("reused_from") is not None}
        for f in NUMERIC_FIELDS:
            v = r.get(f)
            rec[f] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
        if np.isnan(rec["M"]):
            rec["M"] = M_default
        recs.append(rec)
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df["inst"] = list(zip(df["set"], df["grid"], df["yor"], df["pid"]))
    df["W"] = df["algo"].map(weight_of)
    df["optimal_algo"] = df["algo"].map(is_optimal_algo)
    return df


# -- Reference values: C*, LB, UB, strata --
def reference_tables(D, lb_use_invalid=False):
    """(inst, tp, tr) -> C*, K*, LB and UB with sources. Invalid rows are ignored, except that lb_use_invalid also uses
        their lb_raw as a lower bound (the open-list minimum at abort is a valid bound on C*).
    """
    V = D[(D["rep"] == 0) & (D["cat"] != "invalid")]
    Vi = D[(D["rep"] == 0) & (D["cat"] == "invalid") & D["W"].notna() & D["lb_raw"].notna()] if lb_use_invalid else None
    extra_lb = defaultdict(list)
    if Vi is not None:
        for r in Vi.itertuples():
            extra_lb[(r.inst, r.tp, r.tr)].append((r.lb_raw / r.W, r.algo + "(invalid)"))
    ref = {}
    for (inst, tp, tr), g in V.groupby(["inst", "tp", "tr"], sort=False):
        e = {"C": np.nan, "K": np.nan, "C_src": None, "C_disagree": False, "LB": np.nan, "LB_src": None,
             "UB": np.nan, "UB_src": None, "UB_K": np.nan}
        opt = g[g["optimal_algo"] & (g["cat"] == "solved") & g["J"].notna()]
        if len(opt):
            js = opt["J"].values
            i = int(np.argmin(js))
            e["C"], e["K"], e["C_src"] = float(js[i]), float(opt["moves"].values[i]), opt["algo"].values[i]
            e["C_disagree"] = bool(np.nanmax(js) - np.nanmin(js) > EPS)
        lbs = []
        for _, r in g[g["W"].notna()].iterrows():
            if r["cat"] == "solved" and r["optimal_algo"] and np.isfinite(r["J"]):
                lbs.append((r["J"], r["algo"]))
            elif r["cat"] != "solved" and np.isfinite(r["lb_raw"]):
                lbs.append((r["lb_raw"] / r["W"], r["algo"]))
        lbs += extra_lb.get((inst, tp, tr), [])
        if lbs:
            v, s = max(lbs, key=lambda t: t[0])
            e["LB"], e["LB_src"] = float(v), s
        sol = g[(g["cat"] == "solved") & g["J"].notna()]
        if len(sol):
            i = int(np.argmin(sol["J"].values))
            e["UB"], e["UB_src"], e["UB_K"] = float(sol["J"].values[i]), sol["algo"].values[i], float(sol["moves"].values[i])
        ref[(inst, tp, tr)] = e
    for k, lbs in extra_lb.items():       # (instance, TP) with no valid row: lower bounds of invalid rows only
        if k not in ref:
            v, s = max(lbs, key=lambda t: t[0])
            ref[k] = {"C": np.nan, "K": np.nan, "C_src": None, "C_disagree": False, "LB": float(v), "LB_src": s,
                      "UB": np.nan, "UB_src": None, "UB_K": np.nan}
    return ref


REF_SUFFIX = "_unlimited"


def reuse_aliases(rows):
    """Copied rows (runner reused_from: result copied from another TP with the same fixed blocks)
        -> {(set, grid, yor, pid, source TP): [copy TPs]}. The reference run solves only the source TP,
        so its result also applies to the copy TPs.
    """
    out = defaultdict(list)
    for r in rows:
        rf = r.get("reused_from")
        if rf is None:
            continue
        src = str(rf.get("tp") if isinstance(rf, dict) else rf)
        out[(r.get("set"), r.get("grid"), str(r.get("yor")), r.get("pid"), src)].append(str(r.get("tp")))
    return out


def load_reference_runs(paths, access, M, aliases=None):
    """Reference-run results -> (frame, input infos, audit, parse failures).
        Accepts only A* rows of runs without a time limit (or with a --ref_run time cap); the access rule must match
        the main input. Each solved plan is replayed with replay_path and must match the row's (moves, dist),
        otherwise exit. Algorithm names get the _unlimited suffix.
    """
    rraw, infos, bad = load_inputs(paths)
    racc = sorted({r.get("access", "exit") for r in rraw})
    if racc and racc != [access]:
        sys.exit(f"Access rule {racc} of the reference input differs from the main input ({access}).")
    # Reference rows are A* rows with a max_time field: 0 (no limit) or positive (time cap).
    # Comparison rows have no max_time field and are rejected.
    wrong = [(r.get("algo"), r.get("max_time")) for r in rraw
             if not isinstance(r.get("max_time"), (int, float)) or isinstance(r.get("max_time"), bool)
             or r.get("max_time") < 0 or not is_optimal_algo(str(r.get("algo")))]
    if wrong:
        sys.exit(f"--ref_in accepts only A* rows of a reference run (runner --max_time 0, or --ref_run with a time cap): {wrong[:5]}")
    kept, _ = dedupe(rraw)
    fails, n_rep = [], 0
    for r in kept:
        if normalize_status(r.get("status")) != "solved":
            continue
        key = [r.get("grid"), str(r.get("yor")), r.get("pid"), str(r.get("tp"))]
        if r.get("path") is None:
            fails.append({"key": key, "error": "no_path (runner --save_path)"})
            continue
        n_rep += 1
        a = replay_path(r)
        if not (a["ok"] and a["error"] is None and a.get("moves") == r.get("moves") and a.get("dist") == r.get("dist")):
            fails.append({"key": key, "error": a.get("error") or "cost_mismatch"})
    if fails:
        sys.exit(f"Plan verification failed for {len(fails)} reference rows: {fails[:3]}")
    renamed = [dict(r, algo=str(r["algo"]) + REF_SUFFIX) for r in kept]
    n_alias = 0
    for r in list(renamed):                  # same reference solution for the copy TPs
        for tp in (aliases or {}).get((r.get("set"), r.get("grid"), str(r.get("yor")), r.get("pid"), str(r.get("tp"))), ()):
            renamed.append(dict(r, tp=tp))
            n_alias += 1
    audit = {"n_rows": len(kept), "n_replayed": n_rep, "n_fail": 0, "fails": [], "n_alias": n_alias,
             **reference_row_audit(kept, M)}
    return to_frame(renamed, M), infos, audit, bad


def reference_row_audit(rows, M):
    """Audit of reference rows. Solved rows need D < M and K <= K_MAX_OPTIMAL for an optimality certificate.
        Allowed statuses: solved (optimal), mem_limit (open), and time rows with max_time > 0 (open, time cap);
        anything else is a faulty run (WARN). solve_s is informational. Key = [grid, yor, pid, tp].
    """
    out = {"n_solved": 0, "n_memory_cap": 0, "n_time_cap": 0, "n_other": 0, "other_by_status": {},
           "time_caps": [], "dist_ge_M": [], "k_over": []}
    caps = set()
    for r in rows:
        key = [r.get("grid"), str(r.get("yor")), r.get("pid"), str(r.get("tp"))]
        cat = normalize_status(r.get("status"))
        cap = float(r.get("max_time") or 0)
        if cap > 0:
            caps.add(cap)
        if cat == "solved":
            out["n_solved"] += 1
            dist, moves = r.get("dist"), r.get("moves")
            if dist is None or float(dist) >= M or r.get("dist_lt_M") is False:
                out["dist_ge_M"].append(key)
            if moves is None or int(moves) > K_MAX_OPTIMAL:
                out["k_over"].append(key)
        elif cat == "memory":
            out["n_memory_cap"] += 1
        elif cat == "time" and cap > 0:
            out["n_time_cap"] += 1
        else:
            out["n_other"] += 1
            st = str(r.get("status"))
            out["other_by_status"][st] = out["other_by_status"].get(st, 0) + 1
    out["time_caps"] = sorted(caps)
    return out


def strata_map(D):
    """inst -> stratum label (astar@inf, TR on, rep 0)."""
    A = D[(D["algo"] == "astar") & (D["tp"] == "inf") & (D["tr"]) & (D["rep"] == 0)]
    return {r.inst: stratum_of(r.cat, r.nodes) for r in A.itertuples()}


# -- Solve rates --
def solved_at(df, tau):
    t = df["solve_s"]
    return (df["cat"] == "solved") & ((t <= tau + 1e-9) | (t.isna() & (df["_tmax"] <= tau + 1e-9)))


def untimed_before(df, tau):
    """True if df has solved rows without times (development set) and tau is below their T_max."""
    s = (df["cat"] == "solved") & df["solve_s"].isna()
    return bool((s & (df["_tmax"] > tau + 1e-9)).any())


def _groups(g, with_domain_strata=True):
    out = [(dom, "all", gg) for dom, gg in g.groupby("domain")] + [("ALL", "all", g)]
    out += [("ALL", s, gs) for s, gs in g.groupby("stratum")]
    if with_domain_strata:
        out += [(dom, s, gs) for (dom, s), gs in g.groupby(["domain", "stratum"])]
    return out


def solve_rate_table(D, taus, budgets):
    rows = []
    D0 = D[D["rep"] == 0]
    for arm, g in D0.groupby("arm"):
        algo, tp, tr = split_arm(arm)
        has_nodes = g.loc[g["cat"] == "solved", "nodes"].notna().any()
        for dom, st, gg in _groups(g):
            n_tot = len(gg)
            valid = gg[gg["cat"] != "invalid"]
            n_val, n_inv = len(valid), n_tot - len(valid)
            base = {"arm": arm, "algo": algo, "tp": tp, "tr": tr, "domain": dom, "stratum": st,
                    "n_total": n_tot, "n_valid": n_val, "n_invalid": n_inv}
            for tau in taus:
                rec = dict(base, kind="time", threshold=tau)
                if (gg["_tmax"] < tau - 1e-9).any():
                    rec.update({"n_solved": np.nan, "rate": np.nan, "note": "tau>T_max"})
                    rows.append(rec)
                    continue
                if untimed_before(gg, tau):
                    rec.update({"n_solved": np.nan, "rate": np.nan, "note": "no times"})
                    rows.append(rec)
                    continue
                k = int(solved_at(valid, tau).sum())
                lo, hi = wilson(k, n_val)
                rec.update({"n_solved": k, "rate": k / n_val if n_val else np.nan, "ci_lo": lo, "ci_hi": hi,
                            "rate_if_invalid_unsolved": k / n_tot if n_tot else np.nan,
                            "rate_if_invalid_solved": (k + n_inv) / n_tot if n_tot else np.nan, "censored": 0})
                rows.append(rec)
            if not has_nodes:
                continue
            for B in budgets:
                k = int(((valid["cat"] == "solved") & (valid["nodes"] <= B)).sum())
                cens = int(((valid["cat"] == "time") & (valid["nodes"] < B)).sum())
                lo, hi = wilson(k, n_val)
                rows.append(dict(base, kind="expansions", threshold=B, n_solved=k,
                                 rate=k / n_val if n_val else np.nan, ci_lo=lo, ci_hi=hi,
                                 rate_if_invalid_unsolved=k / n_tot if n_tot else np.nan,
                                 rate_if_invalid_solved=(k + n_inv) / n_tot if n_tot else np.nan, censored=cens,
                                 note="lower bound (censored>0)" if cens else ""))
    return pd.DataFrame(rows)


def status_table(D):
    rows = []
    D0 = D[D["rep"] == 0]
    for arm, g in D0.groupby("arm"):
        for dom, gg in list(g.groupby("domain")) + [("ALL", g)]:
            c = Counter(gg["cat"])
            raw = Counter(str(s) for s in gg["status"])
            rows.append({"arm": arm, "domain": dom, "n_rows": len(gg),
                         **{f"n_{k}": int(c.get(k, 0)) for k in CATEGORIES},
                         "raw_statuses": json.dumps(dict(sorted(raw.items())), ensure_ascii=False)})
    return pd.DataFrame(rows)


def effort_summary(D):
    rows = []
    D0 = D[(D["rep"] == 0) & (D["cat"] == "solved")]
    for arm, g in D0.groupby("arm"):
        for dom, gg in list(g.groupby("domain")) + [("ALL", g)]:
            rec = {"arm": arm, "domain": dom, "n_solved": len(gg)}
            # report the three effort metrics separately: expansions (nodes), generated, heuristic evaluations (hd_calls)
            for m in ("elapsed_s", "nodes", "generated", "hd_calls", "peak_rss_mb"):
                v = gg[m].dropna().values
                for q, lab in ((50, "p50"), (90, "p90"), (99, "p99")):
                    rec[f"{m}_{lab}"] = float(np.percentile(v, q)) if len(v) else np.nan
                rec[f"{m}_max"] = float(v.max()) if len(v) else np.nan
                rec[f"{m}_sum"] = float(v.sum()) if len(v) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


# -- Paired comparisons --
class Paired:
    """Rep-0 rows per arm (indexed by inst) plus a result cache. Unit = (contender, baseline, domain, stratum, tau)."""

    def __init__(self, D, n_boot, seed, alpha=0.05, metrics=DESCRIPTIVE_METRICS):
        self.D0 = D[D["rep"] == 0]
        self.by_arm = {a: g.set_index("inst") for a, g in self.D0.groupby("arm")}
        self.n_boot, self.seed, self.alpha = n_boot, seed, alpha
        self.metrics = tuple(metrics)
        self.cache = {}

    def arms(self):
        return set(self.by_arm)

    def default_tau(self, ca, ba):
        return float(min(self.by_arm[ca]["_tmax"].min(), self.by_arm[ba]["_tmax"].min()))

    def unit(self, ca, ba, domain="ALL", stratum="all", tau=None, extra_metrics=()):
        if ca not in self.by_arm or ba not in self.by_arm:
            return None
        tau = self.default_tau(ca, ba) if tau is None else float(tau)
        metrics = tuple(dict.fromkeys(self.metrics + tuple(extra_metrics)))
        key = (ca, ba, domain, stratum, round(tau, 6))
        hit = self.cache.get(key)
        if hit is not None and all(m in hit["metrics"] for m in metrics):
            return hit
        A, B = self.by_arm[ca], self.by_arm[ba]
        common = A.index.intersection(B.index)
        a, b = A.loc[common], B.loc[common]
        if domain != "ALL":
            sel = a["domain"] == domain
            a, b = a[sel], b[sel]
        if stratum != "all":
            sel = a["stratum"] == stratum
            a, b = a[sel], b[sel]
        n_pairs = len(a)
        if n_pairs == 0:
            return None
        valid = (a["cat"] != "invalid").values & (b["cat"] != "invalid").values
        a, b = a[valid], b[valid]
        res = hit or {"key": key, "contender": ca, "baseline": ba, "domain": domain, "stratum": stratum, "tau": tau,
                      "n_pairs": n_pairs, "n_excl_invalid": int((~valid).sum()), "n_valid": int(len(a)),
                      "metrics": {}}
        if hit is None and (untimed_before(a, tau) or untimed_before(b, tau)):
            res["mcnemar"] = {"metric": "solved", "test": "mcnemar_exact", "n_common": int(len(a)), "n_used": 0,
                              "note": "no times"}
        elif hit is None:
            sa, sb = solved_at(a, tau).values, solved_at(b, tau).values
            c_only, b_only = int((sa & ~sb).sum()), int((~sa & sb).sum())
            dd = sa.astype(float) - sb.astype(float)
            kb = "|".join(map(str, key)) + "|solved"
            boots = bootstrap(dd, {"mean": lambda s: s.mean(axis=1)}, self.n_boot, _rng(self.seed, kb))
            lo, hi = pct_ci(boots["mean"], self.alpha)
            res["mcnemar"] = {"metric": "solved", "test": "mcnemar_exact", "n_common": int(len(a)),
                              "n_used": int(len(a)), "c_only": c_only, "b_only": b_only,
                              "both": int((sa & sb).sum()), "neither": int((~sa & ~sb).sum()),
                              "rate_c": float(sa.mean()) if len(sa) else np.nan,
                              "rate_b": float(sb.mean()) if len(sb) else np.nan,
                              "est_name": "rate_diff", "est": float(dd.mean()) if len(dd) else np.nan,
                              "lo": lo, "hi": hi, "p": mcnemar_exact(c_only, b_only)}
        both = solved_at(a, tau).values & solved_at(b, tau).values
        for m in metrics:
            if m in res["metrics"]:
                continue
            cv, bv = a[m].values[both], b[m].values[both]
            ok = np.isfinite(cv) & np.isfinite(bv)
            if both.sum() > 0 and ok.sum() == 0:
                if m in ("elapsed_s", "solve_s", "hd_time") and a["solve_s"].values[both].astype(float).size \
                        and np.isnan(a["solve_s"].values[both].astype(float)).all():
                    res["metrics"][m] = {"metric": m, "n_common": int(both.sum()), "note": "no times"}
                continue        # metric absent for this arm (e.g. nodes of MBP-R)
            kb = "|".join(map(str, key)) + "|" + m
            rec = metric_stats(cv[ok], bv[ok], m, self.n_boot, _rng(self.seed, kb), self.alpha)
            rec["n_common"] = int(both.sum())
            res["metrics"][m] = rec
        self.cache[key] = res
        return res


def unit_rows(res, metrics, family=None):
    """Unit result -> output rows (metric 'solved' = McNemar)."""
    out = []
    base = {"family": family or "", "contender": res["contender"], "baseline": res["baseline"],
            "domain": res["domain"], "stratum": res["stratum"], "tau": res["tau"], "n_pairs": res["n_pairs"],
            "n_excl_invalid": res["n_excl_invalid"], "n_valid": res["n_valid"]}
    for m in metrics:
        rec = res["mcnemar"] if m == "solved" else res["metrics"].get(m)
        if rec is None:
            continue
        row = dict(base)
        row.update({k: v for k, v in rec.items()})
        row["metric"] = m
        if "p" not in row:
            # in a family p = 1 (no evidence; keeps m at its preset size); NaN in exploratory tables
            row["p"] = 1.0 if family else float("nan")
            row.setdefault("note", "no commonly solved pairs")
        out.append(row)
    return out


def descriptive_comparisons(arms):
    """Exploratory comparisons: every arm vs astar at the same TP, algo@TP vs algo@inf, and the ablation-ladder steps."""
    comps = []
    for a in sorted(arms):
        algo, tp, tr = split_arm(a)
        base = arm_of("astar", tp, tr)
        if a != base and base in arms:
            comps.append((a, base))
        if tp != "inf" and arm_of(algo, "inf", tr) in arms:
            comps.append((a, arm_of(algo, "inf", tr)))
    ladder = [("astar_lb_lg", "astar_eager_lg"), ("astar_lg", "astar_lb_lg"), ("astar", "astar_lg"),
              ("astar_eager", "astar_eager_lg"), ("astar", "astar_eager")]
    for c, b in ladder:
        ca, ba = arm_of(c, "inf"), arm_of(b, "inf")
        if ca in arms and ba in arms and (ca, ba) not in comps:
            comps.append((ca, ba))
    return list(dict.fromkeys(comps))


# -- Holm families --
_VS_ASTAR = [["wa_1.05@inf", "astar@inf"], ["wa_1.2@inf", "astar@inf"], ["wa_1.5@inf", "astar@inf"],
             ["wa_2@inf", "astar@inf"], ["gbfs@inf", "astar@inf"]]
_VS_MBPR = [["astar@inf", "mbpr@inf"], ["wa_1.05@inf", "mbpr@inf"], ["gbfs@inf", "mbpr@inf"]]
_WEAK_H = [["astar_h0@inf", "astar@inf"], ["astar_zero@inf", "astar@inf"]]

DEFAULT_FAMILIES = [
    {"id": "solve_vs_astar", "experiment": "search methods", "test": "mcnemar", "metric": "solved",
     "taus": [300], "unit": "domain", "comparisons": _VS_ASTAR, "expected_m": 45,
     "rationale": "WA*(1.05, 1.2, 1.5, 2) and GBFS vs A*: solve rate within tau = T_max. 9 domains x 5 comparisons."},
    {"id": "expansions_vs_astar", "experiment": "search methods", "test": "wilcoxon", "metric": "nodes",
     "taus": [300], "unit": "domain", "comparisons": _VS_ASTAR, "expected_m": 45,
     "rationale": "Expansion ratio (load-independent effort) over commonly solved instances. 9 domains x 5 comparisons."},
    {"id": "time_vs_astar", "experiment": "search methods", "test": "wilcoxon", "metric": "elapsed_s",
     "taus": [300], "unit": "domain", "comparisons": _VS_ASTAR, "expected_m": 45,
     "rationale": "Wall-clock time of the same comparisons, reported separately from expansions. 9 domains x 5 comparisons."},
    {"id": "solve_vs_mbpr", "experiment": "MBP-R", "test": "mcnemar", "metric": "solved",
     "taus": [0.1, 1, 300], "unit": "domain", "comparisons": _VS_MBPR, "expected_m": 81,
     "rationale": "Solve rate of A*, WA*(1.05), GBFS vs MBP-R at tau = 0.1, 1, 300 s. 9 domains x 3 comparisons x 3 taus."},
    {"id": "moves_vs_mbpr", "experiment": "MBP-R", "test": "wilcoxon", "metric": "moves",
     "taus": [300], "unit": "domain", "comparisons": _VS_MBPR, "expected_m": 27,
     "rationale": "Difference in moves K over commonly solved instances (search minus MBP-R). 9 domains x 3 comparisons."},
    {"id": "solve_by_payload", "experiment": "payload level", "test": "mcnemar", "metric": "solved",
     "taus": [300], "unit": "domain",
     "comparisons": [["astar@600", "astar@inf"], ["astar@400", "astar@inf"],
                     ["wa_1.05@600", "wa_1.05@inf"], ["wa_1.05@400", "wa_1.05@inf"]], "expected_m": 36,
     "rationale": "Solve rate with TP 600 and 400 vs inf (A*, WA*(1.05)), first 300 instances. 9 domains x 4 comparisons."},
    {"id": "ladder_h_evals", "experiment": "acceleration ladder", "test": "wilcoxon", "metric": "hd_calls",
     "taus": [300], "unit": "stratum", "strata": ["S1", "S2", "S3", "S4"],
     "comparisons": [["astar_lb_lg@inf", "astar_eager_lg@inf"], ["astar_lg@inf", "astar_lb_lg@inf"]],
     "expected_m": 8,
     "rationale": "Heuristic evaluations: ladder step (ii)/(i) lazy evaluation, (iii)/(ii) tight bound. (iv)/(iii) and (v)/(i) "
                  "have identical h values, hence equal counts by construction, and are left out (identity is in the ladder_identity table). 4 strata x 2 steps."},
    {"id": "ladder_time", "experiment": "acceleration ladder", "test": "wilcoxon", "metric": "elapsed_s",
     "taus": [300], "unit": "stratum", "strata": ["S1", "S2", "S3", "S4"],
     "comparisons": [["astar_lb_lg@inf", "astar_eager_lg@inf"], ["astar_lg@inf", "astar_lb_lg@inf"],
                     ["astar@inf", "astar_lg@inf"], ["astar_eager@inf", "astar_eager_lg@inf"]], "expected_m": 16,
     "rationale": "Time of ladder steps (ii)/(i), (iii)/(ii), (iv)/(iii), (v)/(i). 4 strata x 4 steps."},
    {"id": "weak_h_solve", "experiment": "weak heuristics", "test": "mcnemar", "metric": "solved",
     "taus": [60], "unit": "domain", "comparisons": _WEAK_H, "expected_m": 10,
     "rationale": "Solve rate of h_0 and h = 0 vs h at tau = 60 s. 5 domains x 2 comparisons."},
    {"id": "weak_h_expansions", "experiment": "weak heuristics", "test": "wilcoxon", "metric": "nodes",
     "taus": [60], "unit": "domain", "comparisons": _WEAK_H, "expected_m": 10,
     "rationale": "Same comparisons, expansions over instances commonly solved within 60 s. 5 domains x 2 comparisons."},
]


def run_families(P, families, domains):
    """Compute the unit comparisons of each family and apply Holm within the family. Returns (rows DataFrame, family summaries)."""
    all_rows, summary = [], []
    arms = P.arms()
    for fam in families:
        rows, missing = [], []
        metric = fam["metric"]
        for ca, ba in fam["comparisons"]:
            if ca not in arms or ba not in arms:
                missing.append(f"{ca} vs {ba}")
                continue
            for tau in fam.get("taus") or [None]:
                if fam.get("unit", "domain") == "stratum":
                    units = [("ALL", s) for s in fam.get("strata", ["S1", "S2", "S3", "S4"])]
                else:
                    units = [(d, "all") for d in domains]
                for dom, st in units:
                    res = P.unit(ca, ba, dom, st, tau, extra_metrics=() if metric == "solved" else (metric,))
                    if res is None or res["n_valid"] == 0:
                        continue
                    rows.extend(unit_rows(res, [metric], family=fam["id"]))
        m = len(rows)
        if rows:
            padj = holm([r["p"] for r in rows])
            for r, pa in zip(rows, padj):
                r["p_holm"] = float(pa)
                r["holm_m"] = m
                r["reject_holm"] = bool(pa < fam.get("alpha", 0.05))
                r["experiment"] = fam.get("experiment")
        summary.append({"id": fam["id"], "experiment": fam.get("experiment"), "test": fam["test"], "metric": metric,
                        "taus": fam.get("taus"), "unit": fam.get("unit", "domain"), "m": m,
                        "expected_m": fam.get("expected_m"),
                        "m_matches_expected": (fam.get("expected_m") is None or m == fam.get("expected_m")),
                        "n_reject": int(sum(r["reject_holm"] for r in rows)),
                        "missing_comparisons": missing,
                        "status": "skipped (arms absent)" if m == 0 else
                                  ("partial" if missing or m != fam.get("expected_m", m) else "complete")})
        all_rows.extend(rows)
    return pd.DataFrame(all_rows), summary


def run_descriptive(P, domains, metrics):
    rows = []
    strata = ["all"] + STRATUM_ORDER
    for ca, ba in descriptive_comparisons(P.arms()):
        for dom in domains:
            res = P.unit(ca, ba, dom, "all", None)
            if res:
                rows.extend(unit_rows(res, ("solved",) + tuple(metrics)))
        for st in strata:
            res = P.unit(ca, ba, "ALL", st, None)
            if res:
                rows.extend(unit_rows(res, ("solved",) + tuple(metrics)))
    return pd.DataFrame(rows)


# -- Quality (vs the A* optimum) --
def certified_move_opt_remark3(K, W, M, grid):
    """Post-hoc certificate: the K of a WA*(W) solution equals K* if K < W'/(W' - 1), W' = W*(M + I*J - 1)/M."""
    if W is None or not np.isfinite(K):
        return False
    try:
        I, J = (int(x) for x in str(grid).upper().split("X"))
    except ValueError:
        return False
    Wp = W * (M + I * J - 1) / M
    if Wp <= 1:
        return True
    return K < Wp / (Wp - 1)


def quality_table(D, ref, M):
    """Per-arm quality. (a) Instances solved by A*: share with J = C* and K = K* (Wilson), excess-move distribution,
        relative excess, guarantee violations, certificates. (b) Instances left unsolved by A* (valid) that this arm solved:
        LB gap 0 (proves the number of moves is optimal) and the post-hoc certificate.
    """
    rows = []
    D0 = D[(D["rep"] == 0) & (D["cat"] != "invalid")].copy()
    D0["C"] = [ref.get((i, t, r), {}).get("C", np.nan) for i, t, r in zip(D0["inst"], D0["tp"], D0["tr"])]
    D0["Kstar"] = [ref.get((i, t, r), {}).get("K", np.nan) for i, t, r in zip(D0["inst"], D0["tp"], D0["tr"])]
    D0["LB"] = [ref.get((i, t, r), {}).get("LB", np.nan) for i, t, r in zip(D0["inst"], D0["tp"], D0["tr"])]
    for arm, g in D0.groupby("arm"):
        for dom, st, gg in _groups(g, with_domain_strata=False):
            known = gg[gg["C"].notna()]
            s = known[known["cat"] == "solved"]
            n = len(s)
            rec = {"arm": arm, "domain": dom, "stratum": st, "n_ref": len(known), "n": n}
            if n:
                jopt = int((np.abs(s["J"] - s["C"]) <= EPS).sum())
                kopt = int((s["moves"] == s["Kstar"]).sum())
                ex = (s["moves"] - s["Kstar"]).values
                W = weight_of(split_arm(arm)[0])
                lo1, hi1 = wilson(jopt, n)
                lo2, hi2 = wilson(kopt, n)
                rec.update({"n_J_opt": jopt, "frac_J_opt": jopt / n, "J_opt_lo": lo1, "J_opt_hi": hi1,
                            "n_K_opt": kopt, "frac_K_opt": kopt / n, "K_opt_lo": lo2, "K_opt_hi": hi2,
                            "excess_0": int((ex == 0).sum()), "excess_1": int((ex == 1).sum()),
                            "excess_2": int((ex == 2).sum()), "excess_3": int((ex == 3).sum()),
                            "excess_ge4": int((ex >= 4).sum()), "excess_max": float(ex.max()),
                            "mean_rel_excess": float(((s["J"] - s["C"]) / s["C"]).mean()),
                            "n_below_opt": int((s["J"] < s["C"] - EPS).sum()),
                            "n_wa_bound_violation": int((s["J"] > W * s["C"] + EPS).sum()) if W else np.nan,
                            "n_cert_remark3": int(sum(certified_move_opt_remark3(k, W, M, gr)
                                                      for k, gr in zip(s["moves"], s["grid"]))) if W else np.nan})
            # instances unsolved by A*
            unk = gg[gg["C"].isna() & (gg["cat"] == "solved")]
            rec["n_solved_astar_unsolved"] = len(unk)
            if len(unk):
                klb = np.floor(unk["LB"] / M)
                rec["n_cert_lb_gap0"] = int(((unk["moves"] - klb) == 0).sum())
                W = weight_of(split_arm(arm)[0])
                rec["n_cert_remark3_unsolved"] = (int(sum(certified_move_opt_remark3(k, W, M, gr)
                                                          for k, gr in zip(unk["moves"], unk["grid"])))
                                                  if W else np.nan)
            rows.append(rec)
    return pd.DataFrame(rows)


def unsolved_gap_table(D, ref, strata, M):
    """LB, UB and move-count gap of instances A* (same TP) did not solve: per-instance table and domain summary."""
    A = D[(D["algo"] == "astar") & (D["rep"] == 0) & (D["cat"] != "solved")]
    rows = []
    for r in A.itertuples():
        e = ref.get((r.inst, r.tp, r.tr), {})
        LB, UB = e.get("LB", np.nan), e.get("UB", np.nan)
        klb = math.floor(LB / M) if np.isfinite(LB) else np.nan
        kub = e.get("UB_K", np.nan)
        gap = (kub - klb) if (np.isfinite(kub) and np.isfinite(klb)) else np.nan
        rows.append({"set": r.set, "grid": r.grid, "yor": r.yor, "pid": r.pid, "tp": r.tp, "tr": r.tr,
                     "domain": r.domain, "stratum": strata.get(r.inst, "NA"), "astar_cat": r.cat,
                     "astar_status": r.status, "C": e.get("C", np.nan), "C_src": e.get("C_src"),
                     "LB": LB, "LB_src": e.get("LB_src"), "K_LB": klb,
                     "UB": UB, "UB_src": e.get("UB_src"), "K_UB": kub, "move_gap": gap,
                     "rel_gap": (UB / LB - 1) if (np.isfinite(UB) and np.isfinite(LB) and LB > 0) else np.nan,
                     "cert_move_opt": bool(gap == 0) if np.isfinite(gap) else False})
    per = pd.DataFrame(rows)
    summ = []
    if len(per):
        for (tp, dom), g in list(per.groupby(["tp", "domain"])) + [((t, "ALL"), g) for t, g in per.groupby("tp")]:
            gp = g["move_gap"]
            summ.append({"tp": tp, "domain": dom, "n_astar_unsolved": len(g),
                         "n_astar_invalid": int((g["astar_cat"] == "invalid").sum()),
                         "n_with_LB": int(g["LB"].notna().sum()), "n_with_UB": int(g["UB"].notna().sum()),
                         "gap_0": int((gp == 0).sum()), "gap_1": int((gp == 1).sum()), "gap_2": int((gp == 2).sum()),
                         "gap_3": int((gp == 3).sum()), "gap_ge4": int((gp >= 4).sum()),
                         "no_UB": int(g["UB"].isna().sum()), "gap_negative": int((gp < 0).sum())})
    return per, pd.DataFrame(summ)


# -- Ablation identity, TP effect, repeat variation --
LADDER = ["astar_eager_lg", "astar_lb_lg", "astar_lg", "astar", "astar_eager"]


def ladder_identity(D):
    """Ladder variants (TP inf): equal J and expansions on commonly solved instances, equal heuristic-evaluation
        counts for pairs with the same h, memo hit rate.
    """
    D0 = D[(D["rep"] == 0) & (D["tp"] == "inf") & (D["algo"].isin(LADDER))]
    present = [a for a in LADDER if a in set(D0["algo"])]
    if len(present) < 2:
        return pd.DataFrame()
    piv = {a: D0[D0["algo"] == a].set_index("inst") for a in present}
    common = None
    for a in present:
        s = set(piv[a].index[piv[a]["cat"] == "solved"])
        common = s if common is None else common & s
    common = sorted(common or [])
    rows = []
    ref_a = "astar" if "astar" in present else present[0]
    for a in present:
        g = piv[a].loc[common] if common else piv[a].iloc[:0]
        r0 = piv[ref_a].loc[common] if common else piv[ref_a].iloc[:0]
        rec = {"algo": a, "n_rows": len(piv[a]), "n_solved": int((piv[a]["cat"] == "solved").sum()),
               "n_common_all_ladder": len(common),
               "J_mismatch_vs_" + ref_a: int((np.abs(g["J"].values - r0["J"].values) > EPS).sum()),
               "nodes_mismatch_vs_" + ref_a: int((g["nodes"].values != r0["nodes"].values).sum()),
               "sum_elapsed_s": float(g["elapsed_s"].sum()), "sum_hd_calls": float(g["hd_calls"].sum()),
               "sum_nodes": float(g["nodes"].sum()), "sum_requeued": float(g["requeued"].sum())}
        if algo_base(a) == "astar_eager" and len(g):
            rec["memo_hit_frac"] = float(1 - g["hd_calls"].sum() / g["generated"].sum())
        rows.append(rec)
    for x, y in (("astar_lg", "astar"), ("astar_eager_lg", "astar_eager")):
        if x in present and y in present and common:
            n = int((piv[x].loc[common, "hd_calls"].values != piv[y].loc[common, "hd_calls"].values).sum())
            rows.append({"algo": f"hd_calls {x} = {y}", "n_common_all_ladder": len(common), "hd_calls_mismatch": n})
    return pd.DataFrame(rows)


def tp_effect_table(ref, strata):
    """Per-instance C*(TP) comparison: number of increases, extra-move distribution, violations of C*(400) >= C*(600) >= C*(inf)."""
    by_inst = defaultdict(dict)
    for (inst, tp, tr), e in ref.items():
        if tr and np.isfinite(e.get("C", np.nan)):
            by_inst[inst][tp] = (e["C"], e["K"])
    rows = []
    pairs = [("600", "inf"), ("400", "inf"), ("400", "600")]
    agg = defaultdict(lambda: defaultdict(int))
    for inst, d in by_inst.items():
        dom = f"{inst[1]}/{inst[2]}"
        for lo_tp, hi_tp in pairs:
            if lo_tp in d and hi_tp in d:
                (c1, k1), (c0, k0) = d[lo_tp], d[hi_tp]
                for dd in (dom, "ALL"):
                    a = agg[(lo_tp, hi_tp, dd)]
                    a["n"] += 1
                    a["n_C_increase"] += int(c1 > c0 + EPS)
                    a["n_monotone_violation"] += int(c1 < c0 - EPS)
                    dk = int(k1 - k0)
                    a[f"extra_moves_{min(max(dk, 0), 4) if dk >= 0 else 'neg'}"] += 1
    for (lo_tp, hi_tp, dd), a in sorted(agg.items(), key=lambda t: (t[0][0], t[0][1], domain_sort_key(t[0][2])
                                                                     if t[0][2] != "ALL" else (99,))):
        rows.append({"tp_low": lo_tp, "tp_high": hi_tp, "domain": dd, **dict(a)})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.rename(columns={"extra_moves_4": "extra_moves_ge4"}).fillna(0)
        order = ["tp_low", "tp_high", "domain", "n", "n_C_increase", "n_monotone_violation", "extra_moves_0",
                 "extra_moves_1", "extra_moves_2", "extra_moves_3", "extra_moves_ge4", "extra_moves_neg"]
        for c in order:
            if c not in df.columns:
                df[c] = 0
        df = df[order]
    return df


def repeat_variation(D):
    """If rows with rep >= 1 exist: variation of repeated tasks: CV of elapsed time, mismatches in status, J and expansions."""
    if D["rep"].max() < 1:
        return pd.DataFrame()
    rows = []
    keycols = ["inst", "algo", "tp", "tr"]
    for algo, g in D.groupby("algo"):
        cvs, flips, jm, nm, ng = [], 0, 0, 0, 0
        for _, gg in g.groupby(keycols):
            if len(gg) < 2:
                continue
            ng += 1
            if gg["cat"].nunique() > 1:
                flips += 1
                continue
            if (gg["cat"] == "solved").all():
                e = gg["elapsed_s"].values
                if e.mean() > 0:
                    cvs.append(float(np.std(e, ddof=1) / e.mean()))
                jm += int(gg["J"].nunique() > 1)
                nm += int(gg["nodes"].nunique() > 1)
        rows.append({"algo": algo, "n_tasks_repeated": ng, "n_status_flip": flips, "n_J_mismatch": jm,
                     "n_nodes_mismatch": nm, "n_cv": len(cvs),
                     "cv_p50": float(np.percentile(cvs, 50)) if cvs else np.nan,
                     "cv_p90": float(np.percentile(cvs, 90)) if cvs else np.nan,
                     "cv_max": float(max(cvs)) if cvs else np.nan})
    return pd.DataFrame(rows)


# -- Residual helper --
def residual_summary(records, M=DEFAULT_M, strata=None):
    """Per-state records -> residual table. Record fields:
          kind "path" (default): h and h_star, or h and (C_star, g); h* = C* - g (state on an optimal path).
          kind "root_lb": root of an unsolved instance, h and lb; floor((LB - h)/M) lower-bounds the root residual.
          grid, yor, pid (stratum lookup), tp (optional), i (index on the path; a path record with i = 0 also counts as kind "root").
        Output per (domain|ALL) x (stratum|all) x kind: n, count and share (Wilson) of residual >= 1 move,
        distribution of floor(residual/M) as 0/1/2/3/>=4, admissibility violations (h > h*, kind path only). No median.
    """
    strata = strata or {}
    acc = defaultdict(lambda: {"n": 0, "ge1": 0, "u": Counter(), "viol": 0})
    for rec in records:
        kind = rec.get("kind", "path")
        h = float(rec["h"])
        if kind == "root_lb":
            top = float(rec["lb"])
        elif "h_star" in rec and rec["h_star"] is not None:
            top = float(rec["h_star"])
        else:
            top = float(rec["C_star"]) - float(rec["g"])
        r = top - h
        u = math.floor((r + 1e-9) / M)
        dom = f"{rec.get('grid')}/{rec.get('yor')}"
        inst = (rec.get("set", "dev"), rec.get("grid"), str(rec.get("yor")), rec.get("pid"))
        st = strata.get(inst, "NA")
        kinds = [kind] + (["root"] if kind == "path" and rec.get("i") == 0 else [])
        for kd in kinds:
            for key in ((dom, "all", kd), (dom, st, kd), ("ALL", "all", kd), ("ALL", st, kd)):
                a = acc[key]
                a["n"] += 1
                a["ge1"] += int(r >= M - 1e-9)
                a["u"][min(max(u, 0), 4) if u >= 0 else -1] += 1
                a["viol"] += int(kd != "root_lb" and r < -1e-6)
    rows = []
    for (dom, st, kind), a in acc.items():
        lo, hi = wilson(a["ge1"], a["n"])
        rows.append({"domain": dom, "stratum": st, "kind": kind, "n": a["n"], "n_resid_ge_1move": a["ge1"],
                     "frac_resid_ge_1move": a["ge1"] / a["n"] if a["n"] else np.nan, "ci_lo": lo, "ci_hi": hi,
                     "u0": a["u"][0], "u1": a["u"][1], "u2": a["u"][2], "u3": a["u"][3], "u_ge4": a["u"][4],
                     "u_negative": a["u"][-1], "n_admissibility_violation": a["viol"]})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["kind", "domain", "stratum"],
                            key=lambda s: s.map(lambda v: domain_sort_key(v) if "/" in str(v) else (98, str(v))))
    return df


# -- Plan replay --
def problem_path(set_name, grid, yor, pid):
    if set_name == "gen":
        base = Path(os.environ.get("PSRP_GEN_ROOT", ROOT / "examples" / "general_yards"))
    else:
        base = ROOT / "instances" / set_name
    return base / grid / f"YOR{yor}" / f"problem_{pid}" / f"problem_{pid}.txt"


def apply_move(state, idx, nx, ny):
    """Next state after moving block idx to (nx, ny) (nx = -1: temporary retrieval), with the rules of get_possible_moves:
        movability from movable_block_indices (weight, TI), distance from _get_reachable_positions, TR cost = minimum
        distance to the exit column among reachable positions (0 if already there) with moves + 2.
        Returns (next state, error string).
    """
    from psrp.game_state import GameState
    if idx not in state.movable_block_indices():
        return None, "not_movable"
    blk = state.blocks[idx]
    reach = state._get_reachable_positions(idx)
    if nx == -1:
        if not state.temp_retrieve or blk.is_target:
            return None, "tr_not_allowed"
        exits = state.exit_dists(idx, reach)          # on a general yard this includes the aisle-cell condition (GameState.exit_dists)
        if not exits:
            return None, "tr_no_exit"
        nb = [b.copy() for k, b in enumerate(state.blocks) if k != idx]
        return GameState(nb, state.w, state.h, state.move_count + 2, state.total_distance + min(exits), state,
                         state.transporter, idx, state.temp_retrieve, ti_enabled=state.ti_enabled, move_type="TR",
                         own_blocks=True, yard=state.yard, access=state.access), None
    for x, y, d in reach:
        if x == nx and y == ny:
            nb = [b.copy() for b in state.blocks]
            nb[idx].x, nb[idx].y = nx, ny
            return GameState(nb, state.w, state.h, state.move_count + 1, state.total_distance + d, state,
                             state.transporter, idx, state.temp_retrieve, ti_enabled=state.ti_enabled,
                             move_type="Move", own_blocks=True, yard=state.yard, access=state.access), None
    return None, "unreachable"


def replay_path(row, ti_enabled=True):
    """Replay the path of a result row (runner.encode_path format: [initial block index, x, y]; TR has x = y = -1).
        Returns a dict: ok, error, moves, dist, n_tr, sha_ok. TI is always on; the access rule is the row's 'access' (default 'exit').
    """
    from psrp.game_state import GameState
    from psrp.problem_loader import load_instance
    p = problem_path(row["set"], row["grid"], row["yor"], row["pid"])
    raw = open(p, "rb").read()
    sha_ok = hashlib.sha256(raw).hexdigest()[:16] == row.get("file_sha") if row.get("file_sha") else None
    gw, gh, blocks, yard = load_instance(str(p))
    s = GameState(blocks, gw, gh, transporter=tp_value(row["tp"]), temp_retrieve=bool(row.get("tr", True)),
                  ti_enabled=ti_enabled, yard=yard, access=row.get("access", "exit"))
    cur = list(range(len(blocks)))          # list position -> initial block index
    n_tr = 0
    for step in row["path"]:
        bi, nx, ny = int(step[0]), int(step[1]), int(step[2])
        if bi not in cur:
            return {"ok": False, "error": "block_gone", "sha_ok": sha_ok}
        k = cur.index(bi)
        s2, err = apply_move(s, k, nx, ny)
        if err:
            return {"ok": False, "error": err, "sha_ok": sha_ok}
        if nx == -1:
            cur.pop(k)
            n_tr += 1
        s = s2
    return {"ok": True, "error": None if s.is_solved() else "not_solved_at_end", "solved_end": s.is_solved(),
            "moves": s.move_count, "dist": s.total_distance, "n_tr": n_tr, "sha_ok": sha_ok}


def replay_check(raw_rows_by_key, D, mode, seed):
    """Replay solved rows that have a path and check (K, D, J). mode: 'all', a sample size, or 0."""
    cand = D[(D["rep"] == 0) & (D["cat"] == "solved") & D["has_path"]]
    out = {"n_solved": int(((D["rep"] == 0) & (D["cat"] == "solved")).sum()), "n_with_path": len(cand),
           "mode": str(mode), "n_checked": 0, "n_mismatch": 0, "n_illegal": 0, "n_not_solved_end": 0,
           "n_sha_mismatch": 0, "n_tr_mismatch": 0, "n_missing_file": 0, "examples": [], "seconds": 0.0}
    if mode in (0, "0", "none") or len(cand) == 0:
        return out
    keys = list(cand.index)
    if mode != "all":
        k = min(int(mode), len(keys))
        rng = np.random.default_rng(seed)
        keys = sorted(rng.choice(keys, size=k, replace=False).tolist())
    t0 = time.time()
    for ix in keys:
        r = raw_rows_by_key[ix]
        try:
            res = replay_path(r)
        except FileNotFoundError:
            out["n_missing_file"] += 1
            continue
        out["n_checked"] += 1
        bad = None
        if res.get("sha_ok") is False:
            out["n_sha_mismatch"] += 1
            bad = "sha"
        if not res["ok"]:
            out["n_illegal"] += 1
            bad = res["error"]
        else:
            if not res["solved_end"]:
                out["n_not_solved_end"] += 1
                bad = "not_solved_end"
            M = float(r.get("M") or DEFAULT_M)
            if res["moves"] != r.get("moves") or res["dist"] != r.get("dist") or \
                    abs(M * res["moves"] + res["dist"] - float(r.get("J"))) > EPS:
                out["n_mismatch"] += 1
                bad = f"KD replay ({res['moves']},{res['dist']}) vs row ({r.get('moves')},{r.get('dist')})"
            if r.get("n_tr") is not None and res["n_tr"] != r.get("n_tr"):
                out["n_tr_mismatch"] += 1
                bad = bad or "n_tr"
        if bad and len(out["examples"]) < 10:
            out["examples"].append({"key": [r.get("grid"), r.get("yor"), r.get("pid"), r.get("algo"), r.get("tp")],
                                    "problem": bad})
    out["seconds"] = round(time.time() - t0, 1)
    return out


# -- Integrity audit --
def _pids_from_file(path):
    """runner --pids_file format (JSON dict, JSON list or CSV) -> {(grid, yor): set(pid)}."""
    import csv
    p = Path(path)
    out = defaultdict(set)
    norm_y = lambda y: f"{float(str(y).upper().replace('YOR', '')):g}"
    text = p.read_text()
    if p.suffix.lower() == ".csv":
        rows = [r for r in csv.reader(text.splitlines()) if r and any(x.strip() for x in r)]
        hdr = [x.strip().lower() for x in rows[0]] if rows else []
        gi, yi, pi = ((hdr.index("grid"), hdr.index("yor"), hdr.index("pid")) if {"grid", "yor", "pid"} <= set(hdr)
                      else (0, 1, 2))
        for r in rows[1:] if {"grid", "yor", "pid"} <= set(hdr) else rows:
            out[(r[gi].strip().upper(), norm_y(r[yi]))].add(int(r[pi]))
        return out
    obj = json.loads(text)
    if isinstance(obj, dict):
        for g, d in obj.items():
            for y, pids in d.items():
                out[(g.upper(), norm_y(y))] |= {int(x) for x in pids}
    else:
        for t in obj:
            out[(str(t["grid"]).upper(), norm_y(t["yor"]))].add(int(t["pid"]))
    return out


def expected_keys(info, observed_pids):
    """Row keys expected for one input from the args in its meta_*.json; None if there is no meta."""
    man_path = ROOT / "instances" / "manifest.json"
    man = json.load(open(man_path)) if man_path.exists() else {}
    keys, notes = set(), []
    metas = [m for m in info["metas"] if m.get("args")]
    if not metas:
        return None, ["no meta file; missing-row check skipped"]
    for m in metas:
        a = m["args"]
        set_name = a.get("set", "dev")
        grids, yors = str(a["grids"]).split(","), str(a["yors"]).split(",")
        n_per = man.get("sets", {}).get(set_name, {}).get("n_per_yor")
        pmap = None
        pf = (m.get("pids_file") or {}).get("path") or a.get("pids_file")
        if pf:
            try:
                pmap = _pids_from_file(pf)
            except (OSError, ValueError, KeyError, IndexError):
                notes.append(f"cannot read pids_file: {pf}; using observed problem ids")
        for g in grids:
            for y in yors:
                npd = n_per or max(observed_pids.get((g, y), {0}))
                n = min(a.get("n") or npd, npd)
                pids = set(range(1, n + 1))
                if pmap is not None:
                    pids &= pmap.get((g.upper(), f"{float(y):g}"), set())
                elif pf:
                    pids &= observed_pids.get((g, y), set())
                for pid in pids:
                    for algo in str(a["algos"]).split(","):
                        for tp in str(a["tps"]).split(","):
                            for rep in range(int(m.get("repeat") or 1)):
                                keys.add((set_name, g, y, pid, algo, tp, a.get("tr", "on") == "on", rep))
    return keys, notes


def integrity_checks(D, raw_rows, infos, bad_lines, dup, ref, M, replay, ref_audit=None):
    """List of integrity checks. If ref_audit (from load_reference_runs, with --ref_in) is given, reference-row checks are added."""
    checks = []

    def add(name, ok, count=0, detail="", level="FAIL"):
        checks.append({"check": name, "result": "PASS" if ok else level, "count": int(count) if count == count else 0,
                       "detail": detail})

    add("JSON parsing", not bad_lines, len(bad_lines), "; ".join(f"{b['file']}:{b['line']}" for b in bad_lines[:5]))
    add("duplicate keys (last row used)", dup["n_conflicting_valid"] == 0, dup["n_keys_dup"],
        f"rerun after invalid {dup['n_rerun_of_invalid']}, identical {dup['n_identical']}, "
        f"conflicting valid rows {dup['n_conflicting_valid']}", level="WARN")
    miss_total, extra_total, notes, skipped = 0, 0, [], 0
    for fi, info in enumerate(infos):
        sub = D[D["_src"] == fi]
        obs = defaultdict(set)
        for g, y, pid in zip(sub["grid"], sub["yor"], sub["pid"]):
            obs[(g, y)].add(pid)
        exp, nts = expected_keys(info, obs)
        notes += nts
        if exp is None:
            skipped += 1
            continue
        have = {(r.set, r.grid, r.yor, r.pid, r.algo, r.tp, r.tr, r.rep) for r in sub.itertuples()}
        miss = exp - have
        extra = have - exp
        miss_total += len(miss)
        extra_total += len(extra)
        if miss:
            notes.append(f"input {fi}: {len(miss)} missing, e.g. {sorted(miss)[:3]}")
        if extra:
            notes.append(f"input {fi}: {len(extra)} rows not in meta, e.g. {sorted(extra)[:3]}")
    add("missing rows (vs meta tasks)", miss_total == 0, miss_total,
        ("; ".join(notes) or "none") + (f" ({skipped} inputs without meta skipped)" if skipped else ""))
    if extra_total:
        add("rows outside meta", False, extra_total, "see missing-row notes", level="WARN")
    D0 = D[D["rep"] == 0]
    n_inv = int((D["cat"] == "invalid").sum())
    inv_st = Counter(str(s) for s in D.loc[D["cat"] == "invalid", "status"])
    add("invalid rows 0 (mem_pressure, crashed_*, hard_timeout, memory_error)", n_inv == 0, n_inv,
        json.dumps(dict(inv_st), ensure_ascii=False) + ("; rerun under the same conditions (runner --rerun_invalid)"
                                                        if n_inv else ""))
    n_inf = int((D["cat"] == "infeasible").sum())
    add("infeasible and exhausted rows 0 (all instances feasible)", n_inf == 0, n_inf)
    n_oth = int((D["cat"] == "other").sum())
    add("unknown status 0", n_oth == 0, n_oth, json.dumps(dict(Counter(D.loc[D["cat"] == "other", "status"].astype(str))),
                                                 ensure_ascii=False), level="WARN")
    nonfinite = Counter()
    for r in raw_rows:
        for f in NUMERIC_FIELDS:
            v = r.get(f)
            if isinstance(v, float) and not math.isfinite(v):
                nonfinite[f] += 1
    add("non-finite values 0 (NaN, inf)", not nonfinite, sum(nonfinite.values()), json.dumps(dict(nonfinite)))
    S = D[D["cat"] == "solved"]
    timed = bool(S["solve_s"].notna().any()) or not len(S)
    miss_f = S[["moves", "dist", "J"] + (["solve_s"] if timed else [])].isna().any(axis=1)
    add("required fields of solved rows (moves, dist, J, solve_s)" if timed
        else "required fields of solved rows (moves, dist, J; the input has no times)", not miss_f.any(),
        int(miss_f.sum()))
    Ms = sorted(set(D["M"].dropna()))
    add("single M", len(Ms) <= 1, len(Ms), f"M = {Ms}")
    Sv = S.dropna(subset=["moves", "dist", "J"])
    jbad = np.abs(Sv["J"] - (Sv["M"] * Sv["moves"] + Sv["dist"])) > EPS
    add("J = M·K + D recomputed", not jbad.any(), int(jbad.sum()), f"checked {len(Sv)} rows")
    dbad = Sv["dist"] >= Sv["M"]
    add("all plans D < M", not dbad.any(), int(dbad.sum()),
        f"max D = {Sv['dist'].max():g}" if len(Sv) else "")
    raw_flag_bad = sum(1 for r in raw_rows if r.get("status") == "solved" and r.get("dist_lt_M") is False)
    add("dist_lt_M flag false 0", raw_flag_bad == 0, raw_flag_bad)
    opt = Sv[Sv["optimal_algo"]]
    kbad = opt["moves"] > K_MAX_OPTIMAL
    add(f"optimal plans K <= {K_MAX_OPTIMAL} (A* family)", not kbad.any(), int(kbad.sum()),
        (f"max K of optimal plans = {opt['moves'].max():g}; max K of all plans = {Sv['moves'].max():g} "
         f"({Sv.loc[Sv['moves'].idxmax(), 'algo']})") if len(opt) else "no optimal plans")
    tbad = S["solve_s"] > S["_tmax"] + 1.0
    late_detail = ""
    if tbad.any():                # solved after the limit: unsolved in tau tables, kept in reference tables; count and range per arm
        parts = [f"{al}@{tp}: {len(g)} rows, solve_s {g['solve_s'].min():.1f}–{g['solve_s'].max():.1f} s"
                 for (al, tp), g in S[tbad].groupby(["algo", "tp"], sort=True)]
        late_detail = "solved after the limit (unsolved in tau tables, kept in reference tables): " + "; ".join(parts)
    add("solve_s ≤ T_max (+1 s)", not tbad.any(), int(tbad.sum()), late_detail, level="WARN")
    ebad = S["solve_s"] > S["elapsed_s"] + 1e-6
    add("solve_s ≤ elapsed_s", not ebad.any(), int(ebad.sum()), level="WARN")
    # hd_impl
    def _is_null(v):
        return v is None or (isinstance(v, float) and math.isnan(v))
    ibad = [(a, g) for a, g in zip(D["algo"], D["hd_impl"])
            if not (g == expected_hd_impl(a) or (expected_hd_impl(a) is None and _is_null(g)))]
    add("hd_impl = dom (suffix _lg = legacy; mbpr, h0, zero = null)", not ibad, len(ibad),
        json.dumps(dict(Counter(f"{a}:{g}" for a, g in ibad)), ensure_ascii=False)[:300])
    shas = D.groupby("inst")["file_sha"].nunique()
    add("one file_sha per instance", int((shas > 1).sum()) == 0, int((shas > 1).sum()))
    dis = sum(1 for e in ref.values() if e.get("C_disagree"))
    add("optimal costs of the A* family agree", dis == 0, dis)
    V = D0[(D0["cat"] != "invalid")]
    below, lb_over, wa_viol = 0, 0, 0
    for r in V.itertuples():
        e = ref.get((r.inst, r.tp, r.tr))
        if not e or not np.isfinite(e["C"]):
            continue
        if r.cat == "solved" and np.isfinite(r.J):
            below += int(r.J < e["C"] - EPS)
            if r.W is not None and np.isfinite(r.W) and not r.optimal_algo:
                wa_viol += int(r.J > r.W * e["C"] + EPS)
        elif r.cat != "solved" and r.W is not None and np.isfinite(r.W) and np.isfinite(r.lb_raw):
            lb_over += int(r.lb_raw / r.W > e["C"] + EPS)
    add("no plan cheaper than C*", below == 0, below)
    add("all lower bounds lb_raw/W_a <= C*", lb_over == 0, lb_over)
    add("WA* guarantee J <= W_a*C*", wa_viol == 0, wa_viol)
    tpe = tp_effect_table(ref, {})
    mono = int(tpe.loc[tpe["domain"] == "ALL", "n_monotone_violation"].sum()) if len(tpe) else 0
    add("TP monotonicity C*(400) >= C*(600) >= C*(inf)", mono == 0, mono,
        "no comparable pairs" if not len(tpe) else "")
    if replay["n_checked"] == 0:
        add("plan replay (K, D, J) recomputed", True, 0,
            f"not replayed (solved rows with path {replay['n_with_path']}/{replay['n_solved']}, mode {replay['mode']})",
            level="SKIP")
        checks[-1]["result"] = "SKIP"
    else:
        nb = replay["n_mismatch"] + replay["n_illegal"] + replay["n_not_solved_end"] + replay["n_sha_mismatch"] + \
            replay["n_tr_mismatch"]
        add("plan replay (K, D, J) recomputed", nb == 0, nb,
            f"replayed {replay['n_checked']} / solved rows with path {replay['n_with_path']} / solved rows {replay['n_solved']}; "
            f"mismatch {replay['n_mismatch']}, illegal move {replay['n_illegal']}, unsolved at end {replay['n_not_solved_end']}, "
            f"file hash mismatch {replay['n_sha_mismatch']}, TR count mismatch {replay['n_tr_mismatch']}, "
            f"{replay['seconds']} s")
    if ref_audit is not None:     # reference-run rows (--ref_in)
        add("reference row D < M (dist_lt_M; condition for optimality certificate)", not ref_audit["dist_ge_M"], len(ref_audit["dist_ge_M"]),
            json.dumps(ref_audit["dist_ge_M"][:5]))
        add(f"reference row K <= {K_MAX_OPTIMAL} (condition for optimality certificate)", not ref_audit["k_over"], len(ref_audit["k_over"]),
            json.dumps(ref_audit["k_over"][:5]))
        add("reference row plan replay (K, D match)", ref_audit.get("n_fail", 0) == 0, ref_audit.get("n_fail", 0),
            f"replayed {ref_audit.get('n_replayed', 0)} / solved {ref_audit['n_solved']}")
        add("reference row status (solved = optimal; only mem_limit and time cap = open)", ref_audit["n_other"] == 0,
            ref_audit["n_other"],
            json.dumps(ref_audit["other_by_status"], ensure_ascii=False) + f"; solved {ref_audit['n_solved']}, "
            f"memory cap {ref_audit['n_memory_cap']}, time cap {ref_audit.get('n_time_cap', 0)} "
            f"(cap {ref_audit.get('time_caps', [])} s)", level="WARN")
    return checks


# ── Markdown ─────────────────────────────────────────────────────────────────────
def _f(v, fmt="{:.3g}"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return fmt.format(v)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def _arm_order(arms):
    order = ["astar", "astar_eager_lg", "astar_lb_lg", "astar_lg", "astar_eager", "astar_h0", "astar_zero"]

    def k(a):
        algo, tp, tr = split_arm(a)
        tpk = 0 if tp == "inf" else -float(tp)
        if algo in order:
            ak = (0, order.index(algo), 0)
        elif algo.startswith("wa_"):
            ak = (1, 0, float(algo[3:]))
        elif algo == "gbfs":
            ak = (2, 0, 0)
        else:
            ak = (3, 0, 0)
        return (tpk, ak, tr)
    return sorted(arms, key=k)


def _pct(v):
    return _f(100 * v, "{:.1f}") if v is not None and v == v else "—"


def write_summary(path, ctx):
    D, infos, checks = ctx["D"], ctx["infos"], ctx["checks"]
    L = []
    sets = sorted(set(D["set"]))
    L.append(f"# Statistics summary - {ctx['run_id']}\n")
    L.append(f"Created {ctx['created']} · script `psrp/analysis.py` (git {ctx['git'][:10]}"
             f"{', modified' if ctx['git_dirty'] else ''}) · {len(infos)} inputs, {ctx['n_raw']} rows ({len(D)} by key) · "
             f"bootstrap B = {ctx['n_boot']}, seed {ctx['seed']} · α = {ctx['alpha']}\n")
    if any(s != "test" for s in sets):
        L.append(f"> **Development evidence (dev).** Input sets = {', '.join(map(str, sets))}. Do not report these numbers as final results. "
                 "Measurement conditions may differ from the final protocol.\n")
    L.append("## 1. Inputs\n")
    L.append(md_table(["#", "file", "rows", "T_max (s)", "run git", "dirty", "algos", "TP"],
                      [[i, Path(x["path"]).relative_to(ROOT) if str(x["path"]).startswith(str(ROOT)) else x["path"],
                        x["n_rows"], _f(x["tmax"], "{:g}"),
                        ",".join(sorted({(m.get("git") or "?")[:8] for m in x["metas"]})) or "—",
                        ",".join(sorted({"yes" if m.get("git_dirty") else "no" for m in x["metas"]})) or "—",
                        "; ".join(sorted({str((m.get("args") or {}).get("algos")) for m in x["metas"]})),
                        "; ".join(sorted({str((m.get("args") or {}).get("tps")) for m in x["metas"]}))]
                       for i, x in enumerate(infos)]))
    L.append("\n## 2. Integrity audit\n")
    L.append(md_table(["check", "result", "count", "detail"],
                      [[c["check"], f"**{c['result']}**" if c["result"] != "PASS" else c["result"], c["count"],
                        c["detail"].replace("|", "/")[:400]] for c in checks]))
    st = ctx["status"]
    L.append("\n## 3. Final status (all domains pooled)\n")
    L.append("time = time_limit ∪ hd_timeout ∪ root_hd_timeout, memory = mem_limit, rule failure = MBP-R stuck_*·"
             "no_route·target_not_out, invalid = mem_pressure·crashed_*·hard_timeout·memory_error (excluded from the denominator).\n\n")
    sa = st[st["domain"] == "ALL"].set_index("arm")
    L.append(md_table(["arm", "rows", "solved", "time", "memory", "rule failure", "invalid", "other"],
                      [[a, sa.loc[a, "n_rows"], sa.loc[a, "n_solved"], sa.loc[a, "n_time"], sa.loc[a, "n_memory"],
                        sa.loc[a, "n_rule_failure"], sa.loc[a, "n_invalid"],
                        sa.loc[a, "n_infeasible"] + sa.loc[a, "n_other"]] for a in _arm_order(sa.index)]))
    sr = ctx["solve_rates"]
    taus = ctx["taus"]
    L.append("\n## 4. Solve rates\n")
    L.append("### 4.1 By tau (all domains pooled, valid rows as denominator, Wilson 95%)\n\n")
    t_all = sr[(sr["kind"] == "time") & (sr["domain"] == "ALL") & (sr["stratum"] == "all")]
    rows = []
    for a in _arm_order(set(t_all["arm"])):
        g = t_all[t_all["arm"] == a].set_index("threshold")
        n = int(g["n_valid"].iloc[0])
        cells = []
        for t in taus:
            if t in g.index and g.loc[t, "rate"] == g.loc[t, "rate"]:
                cells.append(f"{int(g.loc[t, 'n_solved'])} ({_pct(g.loc[t, 'rate'])} [{_pct(g.loc[t, 'ci_lo'])}–"
                             f"{_pct(g.loc[t, 'ci_hi'])}])")
            else:
                cells.append("—")
        rows.append([a, n] + cells)
    L.append(md_table(["arm", "n"] + [f"{t:g} s" for t in taus], rows))
    tm = ctx["tmax_main"]
    L.append(f"\n### 4.2 By domain, tau = {tm:g} s (solve rate %, parentheses = invalid count)\n\n")
    td = sr[(sr["kind"] == "time") & (sr["threshold"] == tm) & (sr["stratum"] == "all") & (sr["domain"] != "ALL")]
    doms = sorted(set(td["domain"]), key=domain_sort_key)
    rows = []
    for a in _arm_order(set(td["arm"])):
        g = td[td["arm"] == a].set_index("domain")
        rows.append([a] + [(_pct(g.loc[d, "rate"]) + (f" ({int(g.loc[d, 'n_invalid'])})" if g.loc[d, "n_invalid"] else "")
                            + (f" n={int(g.loc[d, 'n_valid'])}" if d in g.index and g.loc[d, "n_valid"] != g["n_valid"].max() else ""))
                           if d in g.index else "" for d in doms])
    L.append(md_table(["arm"] + doms, rows))
    L.append("\n### 4.3 By expansion budget (all domains pooled; >= marks a lower bound because some rows timed out before the budget)\n\n")
    tb = sr[(sr["kind"] == "expansions") & (sr["domain"] == "ALL") & (sr["stratum"] == "all")]
    buds = sorted(set(tb["threshold"]))
    rows = []
    for a in _arm_order(set(tb["arm"])):
        g = tb[tb["arm"] == a].set_index("threshold")
        rows.append([a] + [(("≥" if g.loc[b, "censored"] else "") + f"{_pct(g.loc[b, 'rate'])}") for b in buds])
    L.append(md_table(["arm"] + [f"≤ {int(b):,}" for b in buds], rows))
    L.append("\n## 5. A\\* expansion strata (astar@inf)\n\n")
    sm = ctx["strata"]
    if sm:
        cnt = defaultdict(Counter)
        for inst, s in sm.items():
            cnt[f"{inst[1]}/{inst[2]}"][s] += 1
        labs = STRATUM_ORDER + sorted({s for c in cnt.values() for s in c} - set(STRATUM_ORDER))
        rows = [[d] + [cnt[d].get(s, 0) for s in labs] for d in sorted(cnt, key=domain_sort_key)]
        tot = Counter()
        for c in cnt.values():
            tot.update(c)
        rows.append(["Total"] + [tot.get(s, 0) for s in labs])
        L.append(md_table(["domain"] + labs, rows))
    else:
        L.append("No astar@inf rows; strata NA.\n")
    L.append("\n## 6. Preset comparisons (Holm, FWER 0.05 within each family)\n\n")
    L.append("Cells: McNemar = solve-rate difference (contender - baseline, percentage points), Wilcoxon effort = median ratio (contender/baseline), Wilcoxon quality = mean difference. `*` = rejected after Holm correction, parentheses = number of pairs (commonly solved). Intervals and p are in paired_primary.csv.\n\n")
    fr = ctx["fam_rows"]
    for fs in ctx["fam_summary"]:
        L.append(f"**{fs['id']}** ({fs['experiment']}, {fs['test']}, {fs['metric']}, τ = {fs['taus']}) — m = {fs['m']}"
                 f" (expected {fs['expected_m']}), rejected {fs['n_reject']}, status {fs['status']}"
                 + (f"; missing comparisons: {', '.join(fs['missing_comparisons'])}" if fs["missing_comparisons"] else "") + "\n\n")
        if fs["m"] == 0:
            continue
        g = fr[fr["family"] == fs["id"]]
        units = sorted(set(zip(g["domain"], g["stratum"])), key=lambda u: (domain_sort_key(u[0]) if u[0] != "ALL"
                                                                           else (0,), STRATUM_ORDER.index(u[1])
                                                                           if u[1] in STRATUM_ORDER else -1))
        ulab = [u[0] if u[1] == "all" else u[1] for u in units]
        rows = []
        for (ca, ba, tau), gg in g.groupby(["contender", "baseline", "tau"], sort=False):
            idx = {(r.domain, r.stratum): r for r in gg.itertuples()}
            cells = []
            for u in units:
                r = idx.get(u)
                if r is None:
                    cells.append("")
                    continue
                if r.metric == "solved":
                    v = f"{100 * r.est:+.1f}"
                    n = r.n_valid
                elif r.est_name == "median_ratio":
                    v = _f(r.est, "×{:.2f}")
                    n = r.n_common
                else:
                    v = _f(r.est, "{:+.2f}")
                    n = r.n_common
                cells.append(f"{v}{'*' if r.reject_holm else ''} ({n})")
            lab = f"{ca} vs {ba}" + (f" @{tau:g}s" if len(fs["taus"] or []) > 1 else "")
            rows.append([lab] + cells)
        L.append(md_table(["comparison"] + ulab, rows))
        L.append("\n")
    q = ctx["quality"]
    L.append("\n## 7. Quality (instances with an A\\* optimum C\\*, all domains pooled)\n\n")
    qa = q[(q["domain"] == "ALL") & (q["stratum"] == "all") & (q["n"] > 0)]
    rows = []
    for a in _arm_order(set(qa["arm"])):
        r = qa[qa["arm"] == a].iloc[0]
        rows.append([a, int(r["n"]), f"{_pct(r['frac_J_opt'])} [{_pct(r['J_opt_lo'])}–{_pct(r['J_opt_hi'])}]",
                     f"{_pct(r['frac_K_opt'])}",
                     f"{int(r['excess_0'])}/{int(r['excess_1'])}/{int(r['excess_2'])}/{int(r['excess_3'])}/{int(r['excess_ge4'])}",
                     _f(r["excess_max"], "{:g}"), _f(100 * r["mean_rel_excess"], "{:.3f}"),
                     _f(r.get("n_wa_bound_violation"), "{:g}"), _f(r.get("n_cert_remark3"), "{:g}"),
                     _f(r.get("n_solved_astar_unsolved"), "{:g}"), _f(r.get("n_cert_lb_gap0"), "{:g}")])
    L.append(md_table(["arm", "n", "J = C* % [Wilson]", "K = K* %", "excess moves 0/1/2/3/>=4", "max", "mean (J-C*)/C* %",
                       "WA* guarantee violations", "post-hoc certified", "solved of A* unsolved", "of which LB gap 0"], rows))
    gs = ctx["gap_summary"]
    L.append("\n## 8. LB, UB and move-count gap of instances A\\* did not solve\n\n")
    L.append("LB = maximum of lb_raw/W_a over valid A\\* and WA\\* rows of the same instance and TP, UB = minimum J of any method. "
             "Gap = K_UB - floor(LB/M) (0 proves that the best plan has the optimal number of moves).\n\n")
    if len(gs):
        L.append(md_table(["TP", "domain", "A* unsolved", "(A* invalid)", "with UB", "gap 0", "1", "2", "3", "≥ 4", "no UB"],
                          [[r.tp, r.domain, r.n_astar_unsolved, r.n_astar_invalid, r.n_with_UB, r.gap_0, r.gap_1,
                            r.gap_2, r.gap_3, r.gap_ge4, r.no_UB] for r in gs.itertuples()]))
    else:
        L.append("No instances left unsolved by A\\*.\n")
    ladder = ctx["ladder"]
    if len(ladder):
        L.append("\n## 9. Ablation ladder: solution identity (instances solved by all ladder variants)\n\n")
        cols = [c for c in ladder.columns if c != "algo"]
        L.append(md_table(["algo"] + cols, [[r["algo"]] + [_f(r[c], "{:.6g}") if isinstance(r[c], float) else
                                                           ("—" if r[c] is None else r[c]) for c in cols]
                                            for _, r in ladder.iterrows()]))
    tpe = ctx["tp_effect"]
    if len(tpe):
        L.append("\n## 10. Change of C\\* with TP (instances A\\* solved at both TPs)\n\n")
        sub = tpe[tpe["domain"] == "ALL"]
        cols = [c for c in sub.columns if c not in ("tp_low", "tp_high", "domain")]
        L.append(md_table(["TP low", "TP high"] + cols,
                          [[r["tp_low"], r["tp_high"]] + [int(r[c]) for c in cols] for _, r in sub.iterrows()]))
    res = ctx.get("residuals")
    if res is not None and len(res):
        L.append("\n## 11. Residuals (share with residual >= 1 move; no median)\n\n")
        sub = res[res["stratum"] == "all"]
        L.append(md_table(["kind", "domain", "n", ">= 1 move", "% [Wilson]", "0/1/2/3/≥4", "admissibility violations"],
                          [[r.kind, r.domain, r.n, r.n_resid_ge_1move,
                            f"{_pct(r.frac_resid_ge_1move)} [{_pct(r.ci_lo)}–{_pct(r.ci_hi)}]",
                            f"{r.u0}/{r.u1}/{r.u2}/{r.u3}/{r.u_ge4}", r.n_admissibility_violation]
                           for r in sub.itertuples()]))
    rv = ctx.get("repeat")
    if rv is not None and len(rv):
        L.append("\n## 12. Repeat variation (rep >= 1)\n\n")
        L.append(md_table(list(rv.columns), [[_f(v, "{:.4g}") if isinstance(v, float) else v for v in r]
                                             for r in rv.itertuples(index=False)]))
    L.append("\n## Definitions and settings\n\n")
    L.append("- Solved at tau = category solved and solve_s <= tau; shown as a dash if tau exceeds the T_max of the rows. Denominator = valid rows (invalid excluded). "
             "solve_rates.csv also has the rates with invalid rows counted as unsolved/solved (rate_if_invalid_*).\n")
    L.append("- Paired comparisons use rep-0 rows of the same instance (set, grid, yor, pid); pairs with an invalid row are dropped (n_excl_invalid). "
             "Wilcoxon uses only instances commonly solved within tau; effort metrics on log(c/b), quality metrics on c - b, zero differences dropped.\n")
    L.append(f"- bootstrap: paired resampling of instances, B = {ctx['n_boot']}, percentile 95% interval, seed per comparison = "
             f"({ctx['seed']}, crc32(comparison key + metric)).\n")
    L.append("- Holm: only within a family (families in metadata.json). Family = (experiment, metric[, tau set]) x (domain or stratum) x comparison set. "
             "Comparisons outside families (paired_all.csv) are exploratory and unadjusted.\n")
    L.append("- Strata: expansions of astar@inf S1 <= 5, S2 6-50, S3 51-500, S4 > 500, S4+ = valid unsolved, INV = A\\* invalid.\n")
    Path(path).write_text("\n".join(L), encoding="utf-8")


# -- Run --
def _git(args):
    try:
        return subprocess.run(["git"] + args, cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def default_out_dir(inputs):
    dirs = [Path(p).resolve().parent for p in inputs]
    common = Path(os.path.commonpath([str(d) for d in dirs]))
    try:
        rel = common.relative_to(ROOT / "results")
        run_id = "_".join(rel.parts) or "results"
    except ValueError:
        run_id = common.name or "run"
    return ROOT / "results" / f"{run_id}_stats", run_id


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inputs", nargs="+", required=True, help="runner results.jsonl (one or more)")
    ap.add_argument("--out_dir", default=None, help="output folder (default results/<run_id>_stats/)")
    ap.add_argument("--n_boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--M", type=float, default=None, help="value of M if rows lack it (default 10000)")
    ap.add_argument("--taus", default="auto", help="comma list, or auto = 0.1, checkpoints and T_max")
    ap.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS))
    ap.add_argument("--families", default=None, help="Holm families JSON (default DEFAULT_FAMILIES)")
    ap.add_argument("--residuals", default=None, help="per-state residual records JSONL (residual_summary format)")
    ap.add_argument("--ref_in", nargs="+", default=None,
                    help="reference run (runner --max_time 0, A* family) results.jsonl; used only for reference values (C*, LB, UB). "
                         "Algorithm names get the _unlimited suffix; not used in comparison statistics")
    ap.add_argument("--replay", default="all", help="plan replay: all | sample size N | 0")
    ap.add_argument("--no_descriptive", action="store_true", help="skip the exploratory comparison table (paired_all.csv)")
    ap.add_argument("--lb_use_invalid", action="store_true",
                    help="also use lb_raw of invalid rows as LB (default: invalid rows are not used anywhere)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    out_dir, run_id = default_out_dir(args.inputs)
    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
        run_id = out_dir.name[:-6] if out_dir.name.endswith("_stats") else out_dir.name
    if out_dir in (ROOT.resolve(), Path.cwd().resolve()):
        sys.exit("--out_dir is the repository root or CWD; use a subfolder such as results/<run_id>_stats/.")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, infos, bad = load_inputs(args.inputs)
    n_raw = len(raw)
    # the row key has no access rule, so mixed rules would silently merge equal keys: reject
    accesses = sorted({r.get("access", "exit") for r in raw})
    if len(accesses) > 1:
        sys.exit(f"Inputs mix access rules: {accesses}; run each rule separately (runner --access).")
    access = accesses[0] if accesses else "exit"
    kept, dup = dedupe(raw)
    M = args.M or DEFAULT_M
    D = to_frame(kept, M)
    if D.empty:
        sys.exit("No rows in the input.")
    raw_by_ix = {i: r for i, r in enumerate(kept)}
    M = float(D["M"].mode().iloc[0])
    smap = strata_map(D)
    D["stratum"] = [smap.get(i, "NA") for i in D["inst"]]
    ref_infos, ref_audit, D_ref = None, None, None
    if args.ref_in:
        D_ref, ref_infos, ref_audit, rbad = load_reference_runs(args.ref_in, access, M, reuse_aliases(kept))
        bad += rbad
    ref = reference_tables(D if D_ref is None else pd.concat([D, D_ref], ignore_index=True), args.lb_use_invalid)

    tmax_main = float(max(x["tmax"] for x in infos))
    if args.taus == "auto":
        taus = {0.1}
        for x in infos:
            taus |= set(x["checkpoints"]) | {x["tmax"]}
        cps = [c.get("t") for r in kept for c in (r.get("checkpoints") or []) if isinstance(c, dict)]
        taus |= {float(t) for t in cps if t is not None}
        taus = sorted(t for t in taus if t <= tmax_main + 1e-9)
    else:
        taus = sorted(float(t) for t in args.taus.split(",") if t.strip())
    budgets = [int(float(b)) for b in args.budgets.split(",") if b.strip()]
    families = json.load(open(args.families)) if args.families else DEFAULT_FAMILIES

    print(f"[analysis] rows {n_raw} (keys {len(D)}), inputs {len(infos)}, output {out_dir}", flush=True)
    replay = replay_check(raw_by_ix, D, args.replay if args.replay == "all" else int(args.replay), args.seed)
    print(f"[analysis] plan replay {replay['n_checked']} rows, {replay['seconds']} s", flush=True)
    checks = integrity_checks(D, raw, infos, bad, dup, ref, M, replay, ref_audit=ref_audit)

    status = status_table(D)
    solve = solve_rate_table(D, taus, budgets)
    effort = effort_summary(D)
    domains = sorted(set(D["domain"]), key=domain_sort_key)
    P = Paired(D, args.n_boot, args.seed, args.alpha)
    fam_rows, fam_summary = run_families(P, families, domains)
    print(f"[analysis] families {len(fam_summary)}, tests {len(fam_rows)} ({time.time() - t_start:.0f} s)", flush=True)
    desc = pd.DataFrame() if args.no_descriptive else run_descriptive(P, domains, DESCRIPTIVE_METRICS)
    print(f"[analysis] exploratory comparisons {len(desc)} rows ({time.time() - t_start:.0f} s)", flush=True)
    quality = quality_table(D, ref, M)
    gap_per, gap_sum = unsolved_gap_table(D, ref, smap, M)
    ladder = ladder_identity(D)
    tpe = tp_effect_table(ref, smap)
    rv = repeat_variation(D)
    resid = None
    if args.residuals:
        recs = [json.loads(l) for l in open_text(args.residuals) if l.strip()]
        resid = residual_summary(recs, M, smap)

    # write outputs
    def w(df, name):
        if df is not None and len(df):
            df.to_csv(out_dir / name, index=False)
            return name
        return None

    files = [w(status, "status_counts.csv"), w(solve, "solve_rates.csv"), w(effort, "effort_summary.csv"),
             w(fam_rows, "paired_primary.csv"), w(desc, "paired_all.csv"), w(quality, "quality_vs_astar.csv"),
             w(gap_per, "unsolved_gap.csv"), w(gap_sum, "unsolved_gap_summary.csv"), w(ladder, "ladder_identity.csv"),
             w(tpe, "tp_effect.csv"), w(rv, "repeat_variation.csv"), w(resid, "residuals.csv"),
             w(pd.DataFrame([{"set": i[0], "grid": i[1], "yor": i[2], "pid": i[3], "stratum": s}
                             for i, s in sorted(smap.items(), key=lambda t: (str(t[0][0]), t[0][1], t[0][2],
                                                                            int(t[0][3])))]), "strata.csv"),
             w(pd.DataFrame(checks), "integrity.csv")]
    json.dump({"checks": checks, "duplicates": dup, "replay": replay, "bad_lines": bad},
              open(out_dir / "integrity.json", "w"), indent=1, ensure_ascii=False, default=str)
    created = time.strftime("%Y-%m-%d %H:%M:%S")
    git = _git(["rev-parse", "HEAD"])
    git_dirty = _git(["status", "--porcelain", "psrp/analysis.py"])
    meta = {"created": created, "run_id": run_id, "command": " ".join([sys.executable, "-m", "psrp.analysis"] +
                                                                       (argv if argv is not None else sys.argv[1:])),
            "git": git, "git_dirty_analysis": git_dirty, "inputs": infos, "n_rows_raw": n_raw, "n_keys": len(D),
            "access": access, "ref_inputs": ref_infos, "ref_audit": ref_audit,
            "M": M, "taus": taus, "budgets": budgets, "tmax_main": tmax_main, "lb_use_invalid": args.lb_use_invalid,
            "bootstrap": {"n_boot": args.n_boot, "seed": args.seed, "interval": "percentile", "alpha": args.alpha,
                          "unit": "instance (paired rows resampled jointly)",
                          "per_comparison_seed": "numpy default_rng([seed, crc32(key|metric)])"},
            "tests": {"solve": "exact McNemar, two-sided, Bin(b+c, 1/2)",
                      "effort": "Wilcoxon signed-rank on log(contender/baseline), two-sided, zeros dropped",
                      "quality": "Wilcoxon signed-rank on contender − baseline, two-sided, zeros dropped",
                      "solve_rate_ci": "Wilson score 95%"},
            "status_map": {"time": sorted(TIME_STATUSES), "memory": sorted(MEM_STATUSES),
                           "invalid": sorted(INVALID_STATUSES) + ["crashed_*", "None"],
                           "rule_failure": sorted(RULE_STATUSES), "infeasible": sorted(INFEASIBLE_STATUSES)},
            "strata": {"source": "astar@inf rep 0 nodes", "bounds": STRATA_BOUNDS[:3] + [("S4", 501, "inf")],
                       "S4+": "valid unsolved", "INV": "A* row invalid", "NA": "no A* row"},
            "families": families, "family_results": fam_summary,
            "replay": {k: v for k, v in replay.items() if k != "examples"},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "scipy": __import__("scipy").__version__, "pandas": pd.__version__},
            "outputs": [f for f in files if f] + ["integrity.json", "summary.md", "metadata.json"],
            "seconds": round(time.time() - t_start, 1)}
    json.dump(meta, open(out_dir / "metadata.json", "w"), indent=1, ensure_ascii=False, default=str)
    ctx = {"D": D, "infos": infos, "checks": checks, "status": status, "solve_rates": solve, "taus": taus,
           "tmax_main": tmax_main, "strata": smap, "fam_rows": fam_rows, "fam_summary": fam_summary,
           "quality": quality, "gap_summary": gap_sum, "ladder": ladder, "tp_effect": tpe, "residuals": resid,
           "repeat": rv, "run_id": run_id, "created": created, "git": git or "?", "git_dirty": bool(git_dirty),
           "n_raw": n_raw, "n_boot": args.n_boot, "seed": args.seed, "alpha": args.alpha}
    write_summary(out_dir / "summary.md", ctx)
    nfail = sum(c["result"] == "FAIL" for c in checks)
    print(f"[analysis] done ({time.time() - t_start:.0f} s). integrity FAIL {nfail}, WARN "
          f"{sum(c['result'] == 'WARN' for c in checks)}. → {out_dir}/summary.md", flush=True)
    return out_dir


if __name__ == "__main__":
    main()

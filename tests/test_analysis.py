"""Tests for psrp/analysis.py ([PASS]/[FAIL] output, not pytest).

    python -m tests.test_analysis

Covers status normalization, Wilson, exact McNemar, Holm, integrity audit, strata, bootstrap, paired metrics,
residuals, plan replay and a small end-to-end run. Tests that read instances/dev use dev instances only.
"""
import glob
import json
import math
import os
import random
import sys
import tempfile
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp import analysis as S      # noqa: E402

M = 10000.0


def _close(a, b, tol=1e-4):
    return abs(a - b) <= tol


# -- Status normalization --
def test_normalize_status():
    cases = {"solved": "solved", "time_limit": "time", "hd_timeout": "time", "root_hd_timeout": "time",
             "mem_limit": "memory", "mem_pressure": "invalid", "hard_timeout": "invalid", "memory_error": "invalid",
             "crashed_-9": "invalid", "crashed_1": "invalid", None: "invalid", "stuck_no_space": "rule_failure",
             "stuck_no_move": "rule_failure", "no_route": "rule_failure", "target_not_out": "rule_failure",
             "infeasible": "infeasible", "exhausted": "infeasible", "node_limit": "other", "weird": "other"}
    for st, cat in cases.items():
        got = S.normalize_status(st)
        assert got == cat, f"{st!r}: {got} != {cat}"
    assert set(cases.values()) <= set(S.CATEGORIES)


# ── Wilson ───────────────────────────────────────────────────────────────────────
def test_wilson():
    lo, hi = S.wilson(5, 10)
    assert _close(lo, 0.236593) and _close(hi, 0.763407), (lo, hi)
    lo, hi = S.wilson(0, 10)
    assert lo == 0.0 and _close(hi, 0.277530), (lo, hi)
    lo, hi = S.wilson(10, 10)
    assert _close(lo, 0.722467, 1e-6) and hi == 1.0, (lo, hi)
    # N = 1000: half-width at most 3.1 points (p = 0.5)
    lo, hi = S.wilson(500, 1000)
    assert 0.0305 < (hi - lo) / 2 < 0.0311, (hi - lo) / 2
    for k, n in ((0, 1), (1, 3), (999, 1000), (37, 41)):
        lo, hi = S.wilson(k, n)
        assert 0 <= lo <= k / n <= hi <= 1, (k, n, lo, hi)
    assert all(math.isnan(v) for v in S.wilson(0, 0))


# -- Exact McNemar --
def test_mcnemar_exact():
    from scipy.stats import binomtest
    assert S.mcnemar_exact(0, 0) == 1.0
    assert _close(S.mcnemar_exact(10, 0), 2 * 0.5 ** 10, 1e-12)
    assert _close(S.mcnemar_exact(3, 7), 0.34375, 1e-12)       # 2·P(X ≤ 3), X ~ Bin(10, 1/2)
    assert S.mcnemar_exact(5, 5) == 1.0
    for b, c in ((1, 0), (0, 6), (12, 30), (40, 41), (3, 17)):
        p = S.mcnemar_exact(b, c)
        assert _close(p, binomtest(b, b + c, 0.5).pvalue, 1e-10), (b, c)
        assert p == S.mcnemar_exact(c, b)                       # symmetric


# ── Holm ─────────────────────────────────────────────────────────────────────────
def test_holm():
    adj = S.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj
    adj = S.holm([0.01, float("nan"), 0.02])                    # NaN leaves the family (m = 2)
    assert math.isnan(adj[1]) and _close(adj[0], 0.02) and _close(adj[2], 0.02), adj
    assert np.allclose(S.holm([0.5, 0.9]), [1.0, 1.0])      # 0.5*2 = 1; monotonicity lifts 0.9 to 1
    assert np.allclose(S.holm([1.0, 1.0, 1e-9]), [1.0, 1.0, 3e-9])
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.uniform(0, 0.2, size=rng.integers(1, 30))
        a = S.holm(p)
        assert np.all(a >= p - 1e-15) and np.all(a <= 1)
        o = np.argsort(p)
        assert np.all(np.diff(a[o]) >= -1e-15)                  # monotone in sorted order
        assert _close(a[o[0]], min(1.0, len(p) * p[o[0]]), 1e-12)
    try:
        from statsmodels.stats.multitest import multipletests
        p = rng.uniform(0, 0.1, size=20)
        assert np.allclose(S.holm(p), multipletests(p, method="holm")[1])
    except ImportError:
        pass


# -- Strata --
def test_strata():
    exp = {0: "S1", 1: "S1", 5: "S1", 6: "S2", 50: "S2", 51: "S3", 500: "S3", 501: "S4", 10 ** 6: "S4"}
    for n, lab in exp.items():
        assert S.stratum_of("solved", n) == lab, (n, S.stratum_of("solved", n))
    for cat in ("time", "memory", "other"):
        assert S.stratum_of(cat, 12) == "S4+"
    assert S.stratum_of("invalid", 3) == "INV"


# -- Small synthetic results --
def _row(pid, algo, status, moves=None, dist=None, J="auto", nodes=None, lb=None, tp="inf", solve_s=None,
         grid="10X10", yor="0.3", **kw):
    if J == "auto":
        J = (M * moves + dist) if moves is not None else None
    r = {"set": "dev", "grid": grid, "yor": yor, "pid": pid, "algo": algo, "tp": tp, "tr": True,
         "file_sha": f"sha{grid}{yor}{pid}", "status": status, "M": M, "hd_impl": S.expected_hd_impl(algo),
         "solve_s": solve_s if solve_s is not None else (0.5 if status == "solved" else None),
         "elapsed_s": solve_s if solve_s is not None else (0.5 if status == "solved" else 300.0),
         "moves": moves, "dist": dist, "J": J, "dist_lt_M": (dist < M) if dist is not None else None,
         "n_tr": 0 if status == "solved" else None, "nodes": nodes, "hd_calls": None if nodes is None else 3 * nodes,
         "generated": None if nodes is None else 10 * nodes, "requeued": 0, "hd_time": 0.0, "lb_raw": lb,
         "checkpoints": [], "path": None, "peak_rss_mb": 40}
    r.update(kw)
    return r


def _prepare(rows, tmax=300.0):
    raw = [dict(r, _src=0, _line=i, _tmax=tmax) for i, r in enumerate(rows)]
    kept, dup = S.dedupe(raw)
    D = S.to_frame(kept)
    smap = S.strata_map(D)
    D["stratum"] = [smap.get(i, "NA") for i in D["inst"]]
    ref = S.reference_tables(D)
    infos = [{"metas": []}]
    replay = S.replay_check({i: r for i, r in enumerate(kept)}, D, 0, 1)
    return raw, kept, dup, D, ref, infos, replay


def _check(checks, name_prefix):
    hits = [c for c in checks if c["check"].startswith(name_prefix)]
    assert len(hits) == 1, (name_prefix, [c["check"] for c in checks])
    return hits[0]


def test_integrity_j_recompute_and_audit():
    rows = [
        _row(1, "astar", "solved", 3, 20, nodes=4),
        _row(1, "wa_1.05", "solved", 3, 22, nodes=3),
        _row(2, "astar", "solved", 4, 30, J=40031.0, nodes=9),            # J ≠ M·K + D
        _row(3, "astar", "solved", 51, 120, nodes=700),                   # optimal plan with K > 50
        _row(4, "gbfs", "solved", 2, 10000, nodes=2),                     # D ≥ M
        _row(5, "astar", "mem_pressure", lb=30000.0),                     # invalid
        _row(5, "astar", "time_limit", lb=30000.0),                       # rerun of the same key (invalid -> valid)
        _row(6, "astar", "crashed_-9"),
        _row(7, "astar", "solved", 2, 5, nodes=2),
        _row(7, "wa_1.05", "time_limit", lb=40000.0),                     # lb/W = 38095 > C* = 20005: violation
        _row(8, "astar", "solved", 2, 5, nodes=2),
        _row(8, "wa_2", "solved", 5, 5, nodes=2),                         # J = 50005 > 2*C*: WA* guarantee violated
    ]
    raw, kept, dup, D, ref, infos, replay = _prepare(rows)
    assert dup["n_keys_dup"] == 1 and dup["n_rerun_of_invalid"] == 1, dup
    checks = S.integrity_checks(D, raw, infos, [], dup, ref, M, replay)
    c = _check(checks, "J = M·K + D")
    assert c["result"] == "FAIL" and c["count"] == 1, c
    c = _check(checks, "all plans D < M")
    assert c["result"] == "FAIL" and c["count"] == 1, c
    c = _check(checks, "optimal plans K <= 50")
    assert c["result"] == "FAIL" and c["count"] == 1, c
    c = _check(checks, "invalid rows 0")
    assert c["result"] == "FAIL" and c["count"] == 1, c          # pid 5 is replaced by its rerun; only pid 6 remains
    c = _check(checks, "all lower bounds")
    assert c["result"] == "FAIL" and c["count"] == 1, c
    c = _check(checks, "WA* guarantee")
    assert c["result"] == "FAIL" and c["count"] == 1, c
    c = _check(checks, "duplicate keys")
    assert c["result"] == "PASS", c
    c = _check(checks, "plan replay")
    assert c["result"] == "SKIP", c
    # a clean input passes all checks
    good = [_row(1, "astar", "solved", 3, 20, nodes=4), _row(1, "wa_1.05", "solved", 3, 22, nodes=3),
            _row(2, "astar", "time_limit", lb=50010.0, nodes=900), _row(2, "wa_1.05", "solved", 6, 30, nodes=40)]
    raw, kept, dup, D, ref, infos, replay = _prepare(good)
    checks = S.integrity_checks(D, raw, infos, [], dup, ref, M, replay)
    bad = [c for c in checks if c["result"] == "FAIL"]
    assert not bad, bad


def test_reference_lb_ub_gap():
    rows = [_row(1, "astar", "time_limit", lb=50010.0, nodes=900),
            _row(1, "wa_1.05", "time_limit", lb=53000.0),                 # 53000/1.05 = 50476 → LB
            _row(1, "gbfs", "solved", 6, 30, nodes=40),                   # UB, K_UB 6
            _row(1, "mbpr", "solved", 5, 44),                             # cheaper UB, K_UB 5
            _row(2, "astar", "solved", 2, 7, nodes=3)]
    raw, kept, dup, D, ref, infos, replay = _prepare(rows)
    e = ref[(("dev", "10X10", "0.3", 1), "inf", True)]
    assert _close(e["LB"], 53000.0 / 1.05) and e["LB_src"] == "wa_1.05", e
    assert e["UB"] == 50044.0 and e["UB_K"] == 5 and e["UB_src"] == "mbpr", e
    per, summ = S.unsolved_gap_table(D, ref, S.strata_map(D), M)
    assert len(per) == 1 and per.iloc[0]["K_LB"] == 5 and per.iloc[0]["move_gap"] == 0 and per.iloc[0]["cert_move_opt"]
    assert per.iloc[0]["stratum"] == "S4+"
    e2 = ref[(("dev", "10X10", "0.3", 2), "inf", True)]
    assert e2["C"] == 20007.0 and e2["LB"] == 20007.0 and e2["K"] == 2


def test_reference_row_audit():
    """Reference-row audit: solved rows need D < M and K <= 50 (FAIL); statuses other than solved and mem_limit warn."""
    rows = [_row(1, "astar", "solved", 3, 20, nodes=400, max_time=0, mem_gb=24),
            _row(2, "astar", "solved", 4, 10050, nodes=5, max_time=0, mem_gb=24),      # D ≥ M → FAIL
            _row(3, "astar", "solved", 51, 10, nodes=5, max_time=0, mem_gb=24),        # K > 50 → FAIL
            _row(4, "astar", "mem_limit", lb=70010.0, nodes=90000, max_time=0, mem_gb=24),
            _row(5, "astar", "time_limit", max_time=0, mem_gb=24)]                       # time row in a run without time limit: WARN
    a = S.reference_row_audit(rows, M)
    assert a["n_solved"] == 3 and a["n_memory_cap"] == 1 and a["n_other"] == 1, a
    assert a["dist_ge_M"] == [["10X10", "0.3", 2, "inf"]] and a["k_over"] == [["10X10", "0.3", 3, "inf"]], a
    assert a["other_by_status"] == {"time_limit": 1}
    raw, kept, dup, D, ref, infos, replay = _prepare([_row(1, "astar", "solved", 3, 20, nodes=4)])
    audit = dict(a, n_replayed=3, n_fail=0)
    checks = S.integrity_checks(D, raw, infos, [], dup, ref, M, replay, ref_audit=audit)
    assert _check(checks, "reference row D < M")["result"] == "FAIL" and _check(checks, "reference row D < M")["count"] == 1
    assert _check(checks, "reference row K <= 50")["result"] == "FAIL"
    assert _check(checks, "reference row plan replay")["result"] == "PASS"
    assert _check(checks, "reference row status")["result"] == "WARN"
    good = S.reference_row_audit(rows[:1] + rows[3:4], M)
    checks = S.integrity_checks(D, raw, infos, [], dup, ref, M, replay, ref_audit=dict(good, n_replayed=1, n_fail=0))
    assert all(_check(checks, p)["result"] == "PASS" for p in ("reference row D < M", "reference row K <= 50", "reference row plan replay",
                                                            "reference row status"))
    checks = S.integrity_checks(D, raw, infos, [], dup, ref, M, replay)          # without a reference input there are no such checks
    assert not [c for c in checks if c["check"].startswith("reference row")]


def test_reference_row_audit_time_cap():
    """A time cap on reference rows (runner --ref_run, --max_time > 0) makes their time rows open instead of WARN; time rows without a cap still WARN."""
    rows = [_row(1, "astar", "solved", 3, 20, nodes=400, max_time=7200, mem_gb=24),
            _row(2, "astar", "mem_limit", lb=70010.0, nodes=90000, max_time=7200, mem_gb=24),
            _row(3, "astar", "time_limit", lb=60010.0, max_time=7200, mem_gb=24),
            _row(4, "astar", "hd_timeout", lb=60010.0, max_time=7200, mem_gb=24),
            _row(5, "astar", "mem_limit", lb=70010.0, nodes=90000, max_time=0, mem_gb=24)]
    a = S.reference_row_audit(rows, M)
    assert (a["n_solved"], a["n_memory_cap"], a["n_time_cap"], a["n_other"]) == (1, 2, 2, 0), a
    assert a["time_caps"] == [7200.0], a
    raw, kept, dup, D, ref, infos, replay = _prepare([_row(1, "astar", "solved", 3, 20, nodes=4)])
    checks = S.integrity_checks(D, raw, infos, [], dup, ref, M, replay, ref_audit=dict(a, n_replayed=1, n_fail=0))
    c = _check(checks, "reference row status")
    assert c["result"] == "PASS" and "time cap 2" in c["detail"], c
    bad = S.reference_row_audit(rows + [_row(6, "astar", "time_limit", max_time=0, mem_gb=24)], M)
    assert bad["n_other"] == 1 and bad["other_by_status"] == {"time_limit": 1} and bad["n_time_cap"] == 2, bad


def test_tmax_warn_per_arm_detail():
    """Rows solved beyond T_max give a WARN whose detail lists count and solve_s range per arm (algo@tp)."""
    rows = [_row(1, "astar", "solved", 3, 20, nodes=4, solve_s=301.5),
            _row(2, "astar", "solved", 2, 5, nodes=2, solve_s=302.9),
            _row(3, "wa_1.05", "solved", 2, 5, solve_s=10.0)]
    raw, kept, dup, D, ref, infos, replay = _prepare(rows)
    c = _check(S.integrity_checks(D, raw, infos, [], dup, ref, M, replay), "solve_s ≤ T_max")
    assert c["result"] == "WARN" and c["count"] == 2, c
    assert "astar@inf" in c["detail"] and "301.5" in c["detail"] and "302.9" in c["detail"] and "wa_1.05" not in c["detail"], c


# -- Bootstrap and paired metrics --
def test_bootstrap_reproducible():
    x = np.random.default_rng(1).normal(size=200)
    f = {"mean": lambda s: s.mean(axis=1)}
    a = S.bootstrap(x, f, 2000, S._rng(7, "k"))["mean"]
    b = S.bootstrap(x, f, 2000, S._rng(7, "k"))["mean"]
    c = S.bootstrap(x, f, 2000, S._rng(7, "k2"))["mean"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    lo, hi = S.pct_ci(a)
    assert lo < x.mean() < hi
    assert abs((hi - lo) / 2 - 1.96 * x.std(ddof=1) / math.sqrt(len(x))) < 0.03
    # B samples regardless of chunk size
    d = S.bootstrap(x, f, 1234, S._rng(7, "k"), max_elems=1000)["mean"]
    assert len(d) == 1234


def test_metric_stats():
    b = np.array([10, 20, 40, 80, 160, 320, 640, 5, 7, 9], float)
    r = S.metric_stats(b / 2, b, "nodes", 500, S._rng(1, "x"))
    assert r["test"] == "wilcoxon_logratio" and _close(r["est"], 0.5) and _close(r["est2"], 0.5)
    assert _close(r["lo"], 0.5) and _close(r["hi"], 0.5) and r["win"] == 10 and r["p"] < 0.01
    r = S.metric_stats(b, b, "elapsed_s", 500, S._rng(1, "x"))
    assert r["p"] == 1.0 and r["n_nonzero"] == 0 and r["tie"] == 10
    r = S.metric_stats(np.array([0, 4, 8.0]), np.array([1, 2, 4.0]), "hd_calls", 100, S._rng(1, "x"))
    assert r["n_zero_excluded"] == 1 and r["n_used"] == 2 and _close(r["est"], 2.0)
    j_b = np.array([20005, 30010, 40020, 50001], float)
    j_c = j_b + np.array([0, 3, 0, 10000])
    r = S.metric_stats(j_c, j_b, "J", 500, S._rng(1, "x"))
    assert r["test"] == "wilcoxon_diff" and _close(r["est"], 10003 / 4) and r["loss"] == 2 and r["tie"] == 2
    assert "est2" in r and r["est2"] > 0


def test_paired_unit_mcnemar():
    rows = []
    for pid in range(1, 21):
        rows.append(_row(pid, "astar", "solved" if pid <= 10 else "time_limit", 3 if pid <= 10 else None,
                         10 if pid <= 10 else None, nodes=100 if pid <= 10 else 5000, lb=None if pid <= 10 else 30000.0))
        rows.append(_row(pid, "wa_1.05", "solved" if pid <= 18 else "time_limit", 3 if pid <= 18 else None,
                         12 if pid <= 18 else None, nodes=10 if pid <= 18 else 9000))
    rows.append(_row(21, "astar", "solved", 2, 3, nodes=2))
    rows.append(_row(21, "wa_1.05", "mem_pressure"))                       # invalid pair: excluded
    raw, kept, dup, D, ref, infos, replay = _prepare(rows)
    P = S.Paired(D, 300, 5)
    u = P.unit("wa_1.05@inf", "astar@inf")
    mc = u["mcnemar"]
    assert u["n_pairs"] == 21 and u["n_excl_invalid"] == 1 and u["n_valid"] == 20
    assert mc["c_only"] == 8 and mc["b_only"] == 0 and _close(mc["p"], 2 * 0.5 ** 8, 1e-12)
    assert _close(mc["est"], 0.4)
    nd = u["metrics"]["nodes"]
    assert nd["n_common"] == 10 and _close(nd["est"], 0.1)
    # cut by tau: solve_s 0.5 > tau = 0.1 means nobody solved it
    u2 = P.unit("wa_1.05@inf", "astar@inf", tau=0.1)
    assert u2["mcnemar"]["both"] == 0 and u2["mcnemar"]["p"] == 1.0


# -- Residuals --
def test_residual_summary():
    recs = [{"grid": "10X10", "yor": "0.5", "pid": 1, "kind": "path", "i": 0, "h": 20010, "C_star": 40020, "g": 0},
            {"grid": "10X10", "yor": "0.5", "pid": 1, "kind": "path", "i": 1, "h": 30010, "C_star": 40020, "g": 10005},
            {"grid": "10X10", "yor": "0.5", "pid": 1, "kind": "path", "i": 2, "h": 0, "C_star": 40020, "g": 40020},
            {"grid": "10X10", "yor": "0.5", "pid": 2, "kind": "path", "i": 0, "h": 10000, "h_star": 9999},   # violation
            {"grid": "10X10", "yor": "0.5", "pid": 3, "kind": "root_lb", "h": 20000, "lb": 52000}]
    df = S.residual_summary(recs, M)
    assert not any("median" in c for c in df.columns)
    allp = df[(df["domain"] == "ALL") & (df["stratum"] == "all") & (df["kind"] == "path")].iloc[0]
    assert allp["n"] == 4 and allp["n_resid_ge_1move"] == 1 and allp["u2"] == 1 and allp["u0"] == 2
    assert allp["u_negative"] == 1 and allp["n_admissibility_violation"] == 1
    root = df[(df["domain"] == "ALL") & (df["stratum"] == "all") & (df["kind"] == "root")].iloc[0]
    assert root["n"] == 2 and root["n_resid_ge_1move"] == 1
    lb = df[(df["domain"] == "ALL") & (df["stratum"] == "all") & (df["kind"] == "root_lb")].iloc[0]
    assert lb["n"] == 1 and lb["u3"] == 1 and lb["n_admissibility_violation"] == 0


# -- Plan replay --
def _dev_problems(k, seed):
    paths = sorted(glob.glob(os.path.join(ROOT, "instances", "dev", "*", "YOR*", "problem_*", "problem_*.txt")))
    random.Random(seed).shuffle(paths)
    return paths[:k]


def test_apply_move_matches_generation():
    """apply_move equals the matching child of get_possible_moves (random states of dev instances, TP inf and 400)."""
    from psrp.game_state import GameState
    from psrp.problem_loader import load_problem
    probs = _dev_problems(12, 3)
    if not probs:
        print("  (instances/dev missing; skipped)")
        return
    rng = random.Random(4)
    checked = 0
    for p in probs:
        W, H, blocks = load_problem(p)
        for tp in (float("inf"), 400.0):
            s = GameState(blocks, W, H, transporter=tp, temp_retrieve=True, ti_enabled=True)
            for _ in range(3):
                kids = s.get_possible_moves()
                for k in kids:
                    i = k.last_moved_block_index
                    if k.move_type == "TR":
                        got, err = S.apply_move(s, i, -1, -1)
                    else:
                        got, err = S.apply_move(s, i, k.blocks[i].x, k.blocks[i].y)
                    assert err is None, (p, err)
                    assert (got.move_count, got.total_distance, got.get_hash()) == \
                        (k.move_count, k.total_distance, k.get_hash()), p
                    checked += 1
                movable = set(s.movable_block_indices())
                for i in range(len(s.blocks)):
                    if i not in movable:
                        assert S.apply_move(s, i, 0, 0)[1] == "not_movable"
                moves = [k for k in kids if k.move_type == "Move"]
                if not moves:
                    break
                s = rng.choice(moves)
    assert checked > 500, checked


def test_replay_path_roundtrip():
    """Solve easy dev instances with A*, encode the path in runner format; replay must reproduce (K, D) and catch tampering."""
    from psrp.problem_loader import load_problem
    from psrp.solver import SearchSolver
    probs = [p for p in _dev_problems(400, 9) if "/10X10/" in p][:6]
    if not probs:
        print("  (instances/dev missing; skipped)")
        return
    import hashlib
    done = 0
    for p in probs:
        W, H, blocks = load_problem(p)
        sol = SearchSolver(W, H, M=M)
        path = sol.solve(blocks, algo="astar", transporter=float("inf"), temp_retrieve=True, ti_enabled=True,
                         node_limit=20000, time_limit=20)
        if not path:
            continue
        sig = lambda b: (b.x, b.y, b.w, b.h, round(b.weight, 2))
        cur = {sig(b): i for i, b in enumerate(blocks)}
        enc = []
        for a, b in zip(path, path[1:]):
            sb = {sig(x) for x in b.blocks}
            gone = [s for s in cur if s not in sb]
            new = [s for s in sb if s not in cur]
            bi = cur.pop(gone[0])
            if new:
                cur[new[0]] = bi
                enc.append([bi, new[0][0], new[0][1]])
            else:
                enc.append([bi, -1, -1])
        parts = p.split(os.sep)
        f = path[-1]
        row = {"set": "dev", "grid": parts[-4], "yor": parts[-3][3:], "pid": int(parts[-2].split("_")[1]),
               "tp": "inf", "tr": True, "path": enc, "moves": f.move_count, "dist": f.total_distance, "M": M,
               "J": M * f.move_count + f.total_distance, "n_tr": sum(1 for st in path if st.move_type == "TR"),
               "file_sha": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]}
        res = S.replay_path(row)
        assert res["ok"] and res["solved_end"] and res["sha_ok"], res
        assert (res["moves"], res["dist"], res["n_tr"]) == (row["moves"], row["dist"], row["n_tr"]), (res, row)
        # tamper: last move off the grid -> illegal
        bad = dict(row, path=enc[:-1] + [[enc[-1][0], 99, 99]])
        assert not S.replay_path(bad)["ok"]
        # tamper: changing dist makes replay_check report a mismatch
        raw = [dict(row, algo="astar", status="solved", solve_s=0.1, elapsed_s=0.1, nodes=1, hd_impl="dom",
                    _src=0, _line=0, _tmax=300.0)]
        raw[0]["dist"] += 1
        raw[0]["J"] += 1
        D = S.to_frame(raw)
        rc = S.replay_check({0: raw[0]}, D, "all", 1)
        assert rc["n_checked"] == 1 and rc["n_mismatch"] == 1, rc
        done += 1
    assert done >= 3, done


# -- End to end --
def test_end_to_end_small():
    rows = []
    rng = random.Random(11)
    for grid in ("10X10", "15X10"):
        for pid in range(1, 16):
            hard = pid > 11
            n_a = rng.choice([2, 4, 30, 700]) if not hard else 5000
            rows.append(_row(pid, "astar", "time_limit" if hard else "solved", None if hard else 4,
                             None if hard else 20 + pid, nodes=n_a, lb=40020.0 if hard else None, grid=grid,
                             solve_s=None if hard else 0.05 * pid))
            for algo, w in (("wa_1.05", 1.05), ("gbfs", None)):
                rows.append(_row(pid, algo, "solved", 4 if algo == "wa_1.05" else 5, 22 + pid,
                                 nodes=max(1, n_a // 5), grid=grid, solve_s=0.02 * pid))
            rows.append(_row(pid, "mbpr", "solved" if pid % 3 else "stuck_no_space", 5 if pid % 3 else None,
                             30 if pid % 3 else None, grid=grid, solve_s=0.01, nodes=None, hd_impl=None))
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "results.jsonl")
        with open(inp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        out = os.path.join(td, "out_stats")
        S.main(["--in", inp, "--out_dir", out, "--n_boot", "200", "--replay", "0"])
        for name in ("summary.md", "metadata.json", "integrity.json", "solve_rates.csv", "status_counts.csv",
                     "paired_primary.csv", "paired_all.csv", "quality_vs_astar.csv", "unsolved_gap.csv"):
            assert os.path.exists(os.path.join(out, name)), name
        meta = json.load(open(os.path.join(out, "metadata.json")))
        fam = {f["id"]: f for f in meta["family_results"]}
        assert fam["solve_vs_astar"]["m"] == 4 and fam["solve_vs_astar"]["status"] == "partial"   # 2 domains x 2 comparisons
        assert fam["ladder_time"]["m"] == 0 and meta["bootstrap"]["n_boot"] == 200
        import pandas as pd
        sr = pd.read_csv(os.path.join(out, "solve_rates.csv"))
        a = sr[(sr.arm == "astar@inf") & (sr.domain == "ALL") & (sr.stratum == "all") & (sr.kind == "time")
               & (sr.threshold == 300)].iloc[0]
        assert a["n_solved"] == 22 and a["n_valid"] == 30
        st = pd.read_csv(os.path.join(out, "status_counts.csv"))
        m = st[(st.arm == "mbpr@inf") & (st.domain == "ALL")].iloc[0]
        assert m["n_rule_failure"] == 10 and m["n_solved"] == 20
        md = open(os.path.join(out, "summary.md")).read()
        assert "Development evidence" in md and "Integrity audit" in md


def run_all_tests():
    tests = [("status normalization", test_normalize_status),
             ("Wilson interval", test_wilson),
             ("exact McNemar", test_mcnemar_exact),
             ("Holm correction", test_holm),
             ("stratum bounds", test_strata),
             ("J recomputation and integrity audit", test_integrity_j_recompute_and_audit),
             ("LB, UB and move gap", test_reference_lb_ub_gap),
             ("reference-row audit (D < M, K <= 50, status)", test_reference_row_audit),
             ("reference-row audit (time-cap rows)", test_reference_row_audit_time_cap),
             ("per-arm summary of rows solved after T_max", test_tmax_warn_per_arm_detail),
             ("bootstrap reproducibility", test_bootstrap_reproducible),
             ("paired metrics (log ratio, difference)", test_metric_stats),
             ("paired-unit McNemar and tau cut", test_paired_unit_mcnemar),
             ("residual helper", test_residual_summary),
             ("apply_move = move generation", test_apply_move_matches_generation),
             ("plan replay round trip and tamper detection", test_replay_path_roundtrip),
             ("small end-to-end run", test_end_to_end_small)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(f"Results: {passed} passed, {len(tests) - passed} failed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

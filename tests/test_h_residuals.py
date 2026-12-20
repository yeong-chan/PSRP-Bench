"""Tests for psrp/h_residuals.py ([PASS]/[FAIL] output, not pytest).

    python -m tests.test_h_residuals

Solves a few development-set instances with A* (including a plan with TR), stores plans in runner.encode_path format
and checks: replay round trip, residual >= 0, h*(goal) = h(goal) = 0, h equals the search h, residual quantization,
tamper detection, a small end-to-end run, and refusal of the test set and bad output locations.
Reads instances/dev only. About 10 s.
"""
import copy
import hashlib
import json
import math
import os
import sys
import tempfile
import traceback
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp import h_residuals as E   # noqa: E402
from psrp import analysis as S       # noqa: E402

M = 10000.0
# Instances A* solves within 1 s: root residual 0, 1 and 2 moves, one plan with a TR (10X10/0.7/33)
DEV_CASES = [("10X10", "0.5", 7), ("10X10", "0.7", 5), ("10X10", "0.7", 33), ("15X10", "0.3", 1),
             ("15X10", "0.7", 22)]
_CACHE = []


def _solved():
    """Solve DEV_CASES with A*; list of (runner-format row, search path), computed once."""
    if _CACHE:
        return _CACHE
    from psrp.problem_loader import load_problem
    from psrp.solver import SearchSolver
    from psrp.runner import encode_path
    for grid, yor, pid in DEV_CASES:
        p = S.problem_path("dev", grid, yor, pid)
        if not p.exists():
            continue
        W, H, blocks = load_problem(str(p))
        sol = SearchSolver(W, H, M=M)
        path = sol.solve(blocks, algo="astar", transporter=float("inf"), temp_retrieve=True, ti_enabled=True,
                         node_limit=10 ** 6, time_limit=60)
        assert path, (grid, yor, pid)
        f = path[-1]
        row = {"set": "dev", "grid": grid, "yor": yor, "pid": pid, "algo": "astar", "tp": "inf", "tr": True,
               "M": M, "file_sha": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16], "status": "solved",
               "hd_impl": "dom", "solve_s": 0.1, "elapsed_s": 0.1, "moves": f.move_count, "dist": f.total_distance,
               "J": f.move_count * M + f.total_distance, "n_tr": sum(1 for s in path if s.move_type == "TR"),
               "nodes": sol.stats["nodes"], "lb_raw": None, "path": encode_path(blocks, path)}
        _CACHE.append((row, path))
    return _CACHE


def _task(row):
    return dict({k: row[k] for k in E.BASE_FIELDS}, kind="path", path=row["path"], C_star=row["J"],
                moves=row["moves"], dist=row["dist"], n_tr=row["n_tr"], ref_C=None)


def test_replay_roundtrip():
    """Replaying the stored plan reproduces the search path (hash, K, D per state), including TR decoding."""
    cases = _solved()
    assert cases, "instances/dev missing"
    n_tr = 0
    for row, path in cases:
        states, err, dims = E.replay_states("dev", row["grid"], row["yor"], row["pid"], "inf", True, row["path"],
                                            row["file_sha"])
        assert err is None, (row["grid"], row["yor"], row["pid"], err)
        assert len(states) == len(path) == len(row["path"]) + 1
        for a, b in zip(states, path):
            assert a.get_hash() == b.get_hash()
            assert (a.move_count, a.total_distance) == (b.move_count, b.total_distance)
            assert a.move_type == b.move_type
        assert states[-1].is_solved()
        n_tr += row["n_tr"]
    assert n_tr >= 1, "no plan contains a TR; change the cases"


def test_residual_nonneg_goal_and_h():
    """Residual >= 0 on every non-goal state, h*(goal) = h(goal) = 0, root h = search h_val, h = fresh solver h_d."""
    from psrp.solver import SearchSolver
    for row, path in _solved():
        recs, info = E.process_task(_task(row))
        assert info["error"] is None and info["goal_ok"] is True and info["n_violation"] == 0, info
        assert len(recs) == len(row["path"]) == info["n_records"]          # the goal state is not recorded
        assert [r["i"] for r in recs] == list(range(len(recs))) and recs[0]["is_root"] and recs[0]["g"] == 0
        assert all(r["residual"] >= 0 and r["admissible"] for r in recs)
        assert abs(recs[0]["h_star"] - row["J"]) < 1e-9 and abs(recs[0]["h"] - path[0].h_val) < 1e-9
        for a, b in zip(recs, recs[1:]):
            assert a["h_star"] - b["h_star"] >= M - 1e-9
        states, err, dims = E.replay_states("dev", row["grid"], row["yor"], row["pid"], "inf", True, row["path"])
        h_of = E.make_h(dims[0], dims[1], M)
        goal = states[-1]
        assert h_of(goal) == 0.0 and row["J"] - (M * goal.move_count + goal.total_distance) == 0.0
        fresh = SearchSolver(dims[0], dims[1], M=M)
        for r, s in zip(recs, states[:-1]):
            assert abs(r["h"] - fresh.heuristic(s)) < 1e-9
            assert r["g"] == M * s.move_count + s.total_distance and r["K_rem"] == goal.move_count - s.move_count


def test_residual_quantization():
    """residual_moves = floor((r + 1e-9)/M), matches the analysis histogram, and lies in {dK - 1, dK}."""
    recs = [r for row, _ in _solved() for r in E.process_task(_task(row))[0]]
    assert any(r["residual_moves"] >= 1 for r in recs) and any(r["residual_moves"] == 0 for r in recs)
    for r in recs:
        assert r["residual_moves"] == math.floor((r["residual"] + 1e-9) / M)
        dK = r["K_rem"] - math.floor(r["h"] / M)
        assert r["residual_moves"] in (dK - 1, dK), r
        assert (r["residual"] >= M) == (r["residual_moves"] >= 1)
    df = S.residual_summary(recs, M)
    allp = df[(df["domain"] == "ALL") & (df["stratum"] == "all") & (df["kind"] == "path")].iloc[0]
    c = Counter(min(r["residual_moves"], 4) for r in recs)
    assert [allp["u0"], allp["u1"], allp["u2"], allp["u3"], allp["u_ge4"]] == [c[0], c[1], c[2], c[3], c[4]]
    assert allp["n_resid_ge_1move"] == sum(r["residual_moves"] >= 1 for r in recs)
    assert allp["n_admissibility_violation"] == 0 and allp["u_negative"] == 0
    root = df[(df["domain"] == "ALL") & (df["stratum"] == "all") & (df["kind"] == "root")].iloc[0]
    assert root["n"] == len(_solved())


def test_tamper_detection():
    """Tampered plan, cost, file hash, C* mismatch and missing plan are reported as errors."""
    row, _ = _solved()[1]
    t = _task(row)
    bad = copy.deepcopy(t)
    bad["path"][0] = [bad["path"][0][0], 99, 99]
    assert E.process_task(bad)[1]["error"].startswith("replay:")
    bad = copy.deepcopy(t)
    bad["C_star"] = t["C_star"] + 1
    assert "C*-g(goal)" in E.process_task(bad)[1]["error"]
    bad = copy.deepcopy(t)
    bad["moves"] = t["moves"] + 1
    assert "KD replay" in E.process_task(bad)[1]["error"]
    bad = copy.deepcopy(t)
    bad["file_sha"] = "0" * 16
    assert E.process_task(bad)[1]["error"] == "replay:sha_mismatch"
    bad = copy.deepcopy(t)
    bad["ref_C"] = t["C_star"] - 1
    assert "C* (A*-family minimum" in E.process_task(bad)[1]["error"]
    bad = copy.deepcopy(t)
    bad["path"] = None
    assert E.process_task(bad)[1]["error"].startswith("no_path")
    bad = copy.deepcopy(t)
    bad["path"] = bad["path"][:-1]                        # without the last move the target is not out
    assert "not_solved_at_end" in E.process_task(bad)[1]["error"]


def test_end_to_end_small():
    """Small results.jsonl through main: record counts, LB = max(A* lb_raw, WA* lb_raw/W) ignoring GBFS,
    invalid A* rows skipped, last row per key used, meta counts, readable by analysis.residual_summary."""
    cases = _solved()
    rows = [dict(r) for r, _ in cases]
    first = dict(rows[0], status="mem_pressure", J=None, moves=None, dist=None, path=None)
    rows.insert(0, first)                                 # earlier invalid row with the same key; the last (solved) row is used
    sha = lambda g, y, p: hashlib.sha256(open(S.problem_path("dev", g, y, p), "rb").read()).hexdigest()[:16]
    u = {"set": "dev", "grid": "10X10", "yor": "0.3", "pid": 1, "tp": "inf", "tr": True, "M": M,
         "file_sha": sha("10X10", "0.3", 1), "hd_impl": "dom", "J": None, "moves": None, "dist": None, "path": None}
    rows += [dict(u, algo="astar", status="time_limit", lb_raw=30005.0),
             dict(u, algo="wa_1.5", status="time_limit", lb_raw=48000.0),          # 48000/1.5 = 32000 → LB
             dict(u, algo="gbfs", status="time_limit", lb_raw=900000.0, hd_impl="dom"),   # not used
             dict(u, algo="astar", pid=2, file_sha=sha("10X10", "0.3", 2), status="mem_pressure", lb_raw=1.0)]
    with tempfile.TemporaryDirectory() as td:
        res = os.path.join(td, "results.jsonl")
        with open(res, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        out = os.path.join(td, "res", "res.jsonl")
        assert E.main(["--in", res, "--set", "dev", "--jobs", "2", "--out", out]) == 0
        recs = [json.loads(l) for l in open(out)]
        meta = json.load(open(os.path.join(td, "res", "res.meta.json")))
        path_recs = [r for r in recs if r["kind"] == "path"]
        assert len(path_recs) == sum(len(r["path"]) for r, _ in cases)
        lb = [r for r in recs if r["kind"] == "root_lb"]
        assert len(lb) == 1 and lb[0]["pid"] == 1 and lb[0]["bound"] is True
        assert abs(lb[0]["lb"] - 32000.0) < 1e-9 and lb[0]["lb_src"] == "wa_1.5"
        assert abs(lb[0]["residual"] - (lb[0]["lb"] - lb[0]["h"])) < 1e-9
        assert lb[0]["residual_moves"] == math.floor((lb[0]["residual"] + 1e-9) / M)
        assert meta["n_errors"] == 0 and meta["n_admissibility_violation"] == 0
        assert meta["n_goal_ok"] == meta["n_goal_checked"] == len(cases)
        assert len(meta["skipped_invalid"]) == 1 and meta["skipped_invalid"][0][2] == 2
        assert meta["output"]["sha256"] == S._sha256(out)
        for r in recs:                                    # fields read by analysis
            assert {"kind", "h", "set", "grid", "yor", "pid", "i"} <= set(r)
            assert ("h_star" in r) if r["kind"] == "path" else ("lb" in r)
        df = S.residual_summary(recs, M)
        assert set(df["kind"]) == {"path", "root", "root_lb"}
        # default output = h_residuals.jsonl in the input folder
        assert E.main(["--in", res, "--set", "dev", "--jobs", "1"]) == 0
        assert os.path.exists(os.path.join(td, "h_residuals.jsonl"))
        # Refusals: test set (before reading input), rows of another set, repo root, instance folder
        for argv, msg in ((["--in", os.path.join(td, "missing.jsonl"), "--set", "test", "--out", out], "allow_test"),
                          (["--in", res, "--set", "test", "--allow_test", "--out", out], "input rows"),
                          (["--in", res, "--set", "dev", "--out", os.path.join(S.ROOT, "x.jsonl")], "repo root"),
                          (["--in", res, "--set", "dev", "--out",
                            os.path.join(S.ROOT, "instances", "dev", "x.jsonl")], "instance folder")):
            try:
                E.main(argv)
                raise AssertionError(f"not refused: {argv}")
            except SystemExit as e:
                assert msg in str(e), (msg, str(e))
        assert not os.path.exists(os.path.join(S.ROOT, "x.jsonl"))


def run_all_tests():
    tests = [("replay round trip (with TR)", test_replay_roundtrip),
             ("residual >= 0, h*(goal) = 0, h = search h", test_residual_nonneg_goal_and_h),
             ("residual quantization = analysis move units", test_residual_quantization),
             ("tamper detection", test_tamper_detection),
             ("small end-to-end (LB, invalid, duplicates, refusals)", test_end_to_end_small)]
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

"""Tests for the independent plan validator (psrp/validate.py).

    python -m tests.test_validate

Hand-made instances: accepted plans under both access rules and rejected plans for every error class.
"""
import contextlib
import gzip
import io
import json
import os
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp import validate as V   # noqa: E402

# 5x3 yard, target 2x1 at the left, one light obstacle in the way
INST_A = "5 3 1\n0 1 2 1 1.00\n3 1 1 1 100.00\n"
# same, obstacle heavier than 400 t
INST_HEAVY = "5 3 1\n0 1 2 1 1.00\n3 1 1 1 500.00\n"
# target in a pocket behind a full wall in column 2
INST_WALL = "5 3 1\n0 1 1 1 1.00\n2 0 1 1 100.00\n2 1 1 1 100.00\n2 2 1 1 100.00\n"
# free cell (0,0) enclosed by blocks 1 and 2
INST_ENCL = "5 3 1\n2 2 2 1 1.00\n1 0 1 1 100.00\n0 1 1 1 100.00\n3 0 1 1 100.00\n"
# block 1 sits at (1,1), the target is free to run along row 0
INST_TR = "5 3 1\n0 0 1 1 1.00\n1 1 1 1 100.00\n"


def inst(text):
    return V.parse_instance(text)


def plan(actions, access="last", tp="inf", **kw):
    p = {"format": "psrp-plan/1", "set": "test", "grid": "5X3", "yor": "0.1", "id": 1,
         "tp": tp, "tr": True, "access": access, "method": "hand", "actions": actions}
    if access is None:
        del p["access"]
    if tp is None:
        del p["tp"]
    p.update(kw)
    return p


def mv(b, x, y, d=None):
    a = {"block": b, "to": [x, y]}
    if d is not None:
        a["d"] = d
    return a


def tr(b, d=None):
    a = {"block": b, "tr": True}
    if d is not None:
        a["d"] = d
    return a


def expect(inst_text, p, code, index=None, **kw):
    r = V.replay(p, inst(inst_text), **kw)
    assert not r.ok and r.code == code, "expected %s, got %s (%s)" % (code, r.code, r.msg)
    if index is not None:
        assert r.index == index, "failing action %s, expected %s" % (r.index, index)


def accept(inst_text, p, K, D, **kw):
    r = V.replay(p, inst(inst_text), **kw)
    assert r.ok, "rejected: %s (%s, action %s)" % (r.code, r.msg, r.index)
    assert (r.K, r.D, r.J) == (K, D, K * V.M + D), (r.K, r.D, r.J)


def test_accept_simple_both_rules():
    for acc in ("last", "exit"):
        accept(INST_A, plan([mv(0, 3, 0, 4)], access=acc), 1, 4)
        accept(INST_A, plan([mv(0, 3, 0)], access=acc, K=1, D=4, J=10004, claim="optimal"), 1, 4)


def test_accept_wall_both_rules():
    for acc in ("last", "exit"):
        accept(INST_WALL, plan([mv(2, 3, 0, 2), mv(0, 4, 1, 4)], access=acc), 2, 6)


def test_accept_tr_both_rules():
    for acc in ("last", "exit"):
        accept(INST_TR, plan([tr(1, 3), mv(0, 4, 0, 4)], access=acc), 3, 7)
        accept(INST_TR, plan([mv(1, 4, 1, 3), mv(0, 4, 0, 4)], access=acc), 2, 7)


def test_not_accessible_blocked_transporter():
    # the target sits in a pocket without a free cell connected to the exit
    for acc in ("last", "exit"):
        expect(INST_WALL, plan([mv(0, 4, 1)], access=acc), "not_accessible", 0)


def test_over_payload():
    expect(INST_HEAVY, plan([mv(1, 3, 2), mv(0, 3, 0)], tp="400"), "over_payload", 0)
    expect(INST_HEAVY, plan([mv(1, 3, 2), mv(0, 3, 0)], tp=400), "over_payload", 0)
    accept(INST_HEAVY, plan([mv(1, 3, 2), mv(0, 3, 0)], tp="600"), 2, 5)
    accept(INST_HEAVY, plan([mv(1, 3, 2), mv(0, 3, 0)], tp="inf"), 2, 5)
    accept(INST_HEAVY, plan([mv(0, 3, 0)], tp="400"), 1, 4)


def test_destination_errors():
    expect(INST_A, plan([mv(0, 3, 1)]), "dest_occupied", 0)
    expect(INST_A, plan([mv(0, 4, 0)]), "dest_outside", 0)
    expect(INST_A, plan([mv(0, -1, 0)]), "dest_outside", 0)
    expect(INST_A, plan([mv(0, 0, 1)]), "same_position", 0)
    expect(INST_ENCL, plan([mv(3, 0, 0)]), "dest_unreachable", 0)


def test_wrong_distance():
    expect(INST_A, plan([mv(0, 3, 0, 3)]), "bad_distance", 0)
    expect(INST_A, plan([mv(0, 3, 0, 5)]), "bad_distance", 0)
    expect(INST_TR, plan([tr(1, 2), mv(0, 4, 0)]), "bad_distance", 0)
    expect(INST_TR, plan([tr(1, 4), mv(0, 4, 0)]), "bad_distance", 0)


def test_tr_errors():
    expect(INST_TR, plan([tr(0)]), "tr_target", 0)
    expect(INST_TR, plan([tr(1), mv(0, 4, 0)], tr=False), "tr_not_allowed", 0)
    expect(INST_TR, plan([tr(1), mv(1, 3, 1)]), "block_removed", 1)
    expect(INST_TR, plan([mv(7, 3, 1)]), "no_such_block", 0)


def test_not_solved_and_goal_before_end():
    expect(INST_A, plan([mv(1, 3, 2)]), "not_solved")
    expect(INST_A, plan([mv(0, 3, 0), mv(1, 3, 2)]), "goal_before_end", 0)
    expect(INST_A, plan([]), "bad_plan")


def test_missing_access_or_tp():
    expect(INST_A, plan([mv(0, 3, 0)], access=None), "missing_access")
    expect(INST_A, plan([mv(0, 3, 0)], tp=None), "missing_tp")
    expect(INST_A, plan([mv(0, 3, 0)], access="sometimes"), "bad_plan")


def test_claim_mismatch():
    for kw in ({"K": 2}, {"D": 5}, {"J": 10005}, {"J": 20004}):
        expect(INST_A, plan([mv(0, 3, 0)], **kw), "claim_mismatch")


def test_k_over_50_for_optimal_claim():
    osc = [mv(1, 3, 2 if j % 2 == 0 else 1) for j in range(50)]
    p = plan(osc + [mv(0, 3, 0)])
    accept(INST_A, p, 51, 54)
    expect(INST_A, dict(p, claim="optimal"), "k_over_50")
    accept(INST_A, dict(p, claim="feasible"), 51, 54)


def test_d_below_M():
    old = V.M
    try:
        V.M = 4
        expect(INST_A, plan([mv(0, 3, 0)]), "d_too_large")
    finally:
        V.M = old


def test_lower_bound():
    expect(INST_A, plan([mv(0, 3, 0)]), "below_lb", lb=10005)
    accept(INST_A, plan([mv(0, 3, 0)]), 1, 4, lb=10004)
    accept(INST_A, plan([mv(0, 3, 0)]), 1, 4, lb=None)


def test_digest_and_instance_checks():
    i = V.parse_instance(INST_A, sha256="ab" * 32)
    r = V.replay(plan([mv(0, 3, 0)], instance_sha256="cd" * 32), i)
    assert not r.ok and r.code == "digest_mismatch"
    assert V.replay(plan([mv(0, 3, 0)], instance_sha256="ab" * 32), i).ok
    for bad in ("5 3 1\n0 1 2 1 1\n1 1 1 1 1\n", "5 3 1\n4 1 2 1 1\n"):
        try:
            V.parse_instance(bad)
        except V.PlanError as e:
            assert e.code == "bad_instance"
        else:
            raise AssertionError("bad instance accepted")


def test_target_over_payload():
    expect("5 3 1\n0 1 2 1 500.00\n", plan([mv(0, 3, 1)], tp="400"), "target_unmovable")


# After the target is set down at (3,2) the free cells (4,0) and (4,2) of the exit column are cut off from the rest of the
# yard. Under "last" the transporter stands beside the target, which borders (4,2): it can leave the yard and handle
# block 2; under "exit" it is always outside and reaches only blocks bordering the two isolated exit cells.
INST_LAST = ("5 3 1\n2 0 1 1 1.00\n3 0 1 1 100.00\n0 1 1 1 100.00\n4 1 1 1 100.00\n0 2 1 1 100.00\n",
             [mv(0, 3, 2, 3), mv(2, 1, 1, 1), mv(0, 4, 2, 1)])


def test_access_rules_differ():
    text, acts = INST_LAST
    accept(text, plan(acts, access="last"), 3, 5)
    expect(text, plan(acts, access="exit"), "not_accessible", 1)
    # block 3 borders the isolated exit cells, so it is accessible under both rules
    accept(text, plan([mv(0, 3, 2), mv(3, 3, 1, 1), mv(0, 4, 2)], access="exit"), 3, 5)


def test_cli_and_files():
    with tempfile.TemporaryDirectory() as root:
        d = os.path.join(root, "instances", "test", "5X3", "YOR0.1", "problem_1")
        os.makedirs(d)
        with open(os.path.join(d, "problem_1.txt"), "w") as f:
            f.write(INST_A)
        good = plan([mv(0, 3, 0, 4)], K=1, D=4, J=10004)
        bad = plan([mv(0, 3, 0, 3)])
        jl = os.path.join(root, "good.jsonl")
        with open(jl, "w") as f:
            f.write(json.dumps(good) + "\n" + json.dumps(good) + "\n")
        gz = os.path.join(root, "mixed.jsonl.gz")
        with gzip.open(gz, "wt") as f:
            f.write(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
        one = os.path.join(root, "one.json")
        with open(one, "w") as f:
            json.dump(good, f)
        lb = os.path.join(root, "lb.csv")
        with open(lb, "w") as f:
            f.write("grid,yor,id,tp,lb\n5X3,0.1,1,inf,10005\n")
        with contextlib.redirect_stdout(io.StringIO()):
            assert V.main([jl, "--root", root]) == 0
            assert V.main([one, "--root", root]) == 0
            assert V.main([gz, "--root", root]) == 1
            assert V.main([one, "--root", root, "--lb_csv", lb]) == 1
        missing = plan([mv(0, 3, 0)], id=9)
        r = V.validate_plan(missing, root)
        assert not r.ok and r.code == "no_instance"


def run_all_tests():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("[PASS] %s" % name)
        except Exception:
            failed += 1
            print("[FAIL] %s" % name)
            traceback.print_exc()
    print("%d/%d passed" % (len(tests) - failed, len(tests)))
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)

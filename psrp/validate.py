"""Independent plan validator for PSRP-Bench (stdlib only, shares no code with the search).

    python -m psrp.validate PLAN.json|PLANS.jsonl[.gz] [--root PATH] [--lb_csv FILE]

A plan (psrp-plan/1) is replayed from the initial state under its stated access rule
("last" or "exit") and payload level ("inf" or tonnes). Exit code 0 if every plan passes.
The optional lower-bound CSV (e.g. reference/test/reference_solutions.csv) has columns grid, yor, id, tp, lb and
optionally set (header names case-insensitive; "pid" is accepted for id, "lower_bound" for lb; a missing tp or set
column applies to all levels or sets).
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import deque
from dataclasses import dataclass, field

M = 10000
K_OPTIMAL_MAX = 50
FORMAT = "psrp-plan/1"


class Instance:
    def __init__(self, W, H, blocks, sha256=None):
        self.W, self.H, self.blocks, self.sha256 = W, H, blocks, sha256  # blocks: [(x, y, w, h, weight)]


class PlanError(Exception):
    def __init__(self, code, msg="", index=None):
        super().__init__(msg)
        self.code, self.msg, self.index = code, msg, index


@dataclass
class Result:
    ok: bool
    code: str = "ok"
    index: int = None
    msg: str = ""
    K: int = None
    D: int = None
    J: int = None
    key: tuple = field(default=None)


def parse_instance(text, sha256=None):
    lines = [ln.split() for ln in text.strip().splitlines() if ln.strip()]
    if not lines or len(lines[0]) < 2:
        raise PlanError("bad_instance", "header")
    W, H = int(lines[0][0]), int(lines[0][1])
    blocks = []
    for ln in lines[1:]:
        if len(ln) != 5:
            raise PlanError("bad_instance", "block line %r" % " ".join(ln))
        x, y, w, h = (int(v) for v in ln[:4])
        blocks.append((x, y, w, h, float(ln[4])))
    if not blocks:
        raise PlanError("bad_instance", "no blocks")
    seen = {}
    for i, (x, y, w, h, _) in enumerate(blocks):
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > W or y + h > H:
            raise PlanError("bad_instance", "block %d outside the yard" % i)
        for c in _cells(x, y, w, h):
            if c in seen:
                raise PlanError("bad_instance", "blocks %d and %d overlap" % (seen[c], i))
            seen[c] = i
    return Instance(W, H, blocks, sha256)


def load_instance(path):
    with open(path, "rb") as f:
        raw = f.read()
    return parse_instance(raw.decode(), hashlib.sha256(raw).hexdigest())


def _cells(x, y, w, h):
    return [(x + i, y + j) for j in range(h) for i in range(w)]


def parse_tp(v):
    if v is None:
        raise PlanError("missing_tp", "plan does not state tp")
    if isinstance(v, str) and v.strip().lower() in ("inf", "infinity", "∞"):
        return float("inf")
    try:
        q = float(v)
    except (TypeError, ValueError):
        raise PlanError("bad_plan", "tp %r" % (v,))
    if q != q or q <= 0:
        raise PlanError("bad_plan", "tp %r" % (v,))
    return q


class State:
    """Placement of the blocks still in the yard and where the transporter stands.
    last is None when it is outside the yard (initial state, after a TR), else the block it just set down."""

    def __init__(self, inst):
        self.pos = {i: (b[0], b[1]) for i, b in enumerate(inst.blocks)}
        self.last = None

    def occupancy(self, inst):
        occ = {}
        for i, (x, y) in self.pos.items():
            b = inst.blocks[i]
            for c in _cells(x, y, b[2], b[3]):
                occ[c] = i
        return occ


def _flood(inst, occ, seeds):
    W, H = inst.W, inst.H
    seen = set()
    dq = deque()
    for c in seeds:
        if c not in occ and c not in seen and 0 <= c[0] < W and 0 <= c[1] < H:
            seen.add(c)
            dq.append(c)
    while dq:
        x, y = dq.popleft()
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in occ and n not in seen:
                seen.add(n)
                dq.append(n)
    return seen


def _border(inst, cells):
    cs = set(cells)
    out = set()
    for x, y in cs:
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= n[0] < inst.W and 0 <= n[1] < inst.H and n not in cs:
                out.add(n)
    return out


def transporter_region(inst, st, occ, access):
    """Return (R, out): the transporter region and whether the transporter can leave the yard."""
    W, H = inst.W, inst.H
    r_exit = _flood(inst, occ, [(W - 1, y) for y in range(H)])
    if access == "exit" or st.last is None or st.last not in st.pos:
        return r_exit, True
    b = inst.blocks[st.last]
    x, y = st.pos[st.last]
    cells = _cells(x, y, b[2], b[3])
    r_b = _flood(inst, occ, _border(inst, cells))
    out = any(c[0] == W - 1 for c in cells) or any(c[0] == W - 1 for c in r_b)
    return (r_b | r_exit if out else r_b), out


def accessible(inst, st, occ, access, tp):
    """The set A(s) of blocks that can be handled: within the payload and accessible."""
    r, out = transporter_region(inst, st, occ, access)
    res = set()
    for i, (x, y) in st.pos.items():
        b = inst.blocks[i]
        if b[4] > tp:
            continue
        cells = _cells(x, y, b[2], b[3])
        if out and any(c[0] == inst.W - 1 for c in cells):
            res.add(i)
        elif _border(inst, cells) & r:
            res.add(i)
    return res


def reach(inst, st, occ, i):
    """Shortest path length (unit steps) from the current position of block i to every position its
    footprint can reach through free cells; returns {(x, y): d}."""
    W, H = inst.W, inst.H
    _, _, w, h, _ = inst.blocks[i]
    # prefix sums of cells occupied by other blocks give an O(1) footprint test
    ps = [[0] * (W + 1) for _ in range(H + 1)]
    for yy in range(H):
        for xx in range(W):
            o = 1 if occ.get((xx, yy), i) != i else 0
            ps[yy + 1][xx + 1] = o + ps[yy][xx + 1] + ps[yy + 1][xx] - ps[yy][xx]

    def free(px, py):
        if px < 0 or py < 0 or px + w > W or py + h > H:
            return False
        return ps[py + h][px + w] - ps[py][px + w] - ps[py + h][px] + ps[py][px] == 0

    start = st.pos[i]
    dist = {start: 0}
    dq = deque([start])
    while dq:
        p = dq.popleft()
        for n in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
            if n not in dist and free(*n):
                dist[n] = dist[p] + 1
                dq.append(n)
    return dist


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def replay(plan, inst, lb=None):
    """Replay one plan on its instance; returns a Result. lb: lower bound on J for (instance, level) or None."""
    key = (plan.get("grid"), str(plan.get("yor")), plan.get("id"), str(plan.get("tp")), plan.get("method"))
    try:
        K, D = _replay(plan, inst)
        J = K * M + D
        _check_claims(plan, K, D, J, lb)
        return Result(True, "ok", None, "", K, D, J, key)
    except PlanError as e:
        return Result(False, e.code, e.index, e.msg or e.code, key=key)


def _replay(plan, inst):
    if plan.get("format") not in (None, FORMAT):
        raise PlanError("bad_plan", "format %r" % plan.get("format"))
    access = plan.get("access")
    if access is None:
        raise PlanError("missing_access", "plan does not state access")
    if access not in ("last", "exit"):
        raise PlanError("bad_plan", "access %r" % (access,))
    tp = parse_tp(plan.get("tp"))
    tr_on = plan.get("tr", True)
    if not isinstance(tr_on, bool):
        raise PlanError("bad_plan", "tr %r" % (tr_on,))
    sha = plan.get("instance_sha256")
    if sha and inst.sha256 and sha != inst.sha256:
        raise PlanError("digest_mismatch", "instance digest differs")
    actions = plan.get("actions")
    if not isinstance(actions, list) or not actions:
        raise PlanError("bad_plan", "no actions")
    if inst.blocks[0][4] > tp:
        raise PlanError("target_unmovable", "target heavier than the payload level")
    W = inst.W
    st = State(inst)
    if _at_exit(inst, st, 0):
        raise PlanError("bad_plan", "target at the exit in the initial state")
    K = D = 0
    for idx, a in enumerate(actions):
        if not isinstance(a, dict) or not _is_int(a.get("block")):
            raise PlanError("bad_action", "action %d has no integer block" % idx, idx)
        i = a["block"]
        if not 0 <= i < len(inst.blocks):
            raise PlanError("no_such_block", "block %d" % i, idx)
        if i not in st.pos:
            raise PlanError("block_removed", "block %d already retrieved" % i, idx)
        if inst.blocks[i][4] > tp:
            raise PlanError("over_payload", "block %d weighs %g t" % (i, inst.blocks[i][4]), idx)
        occ = st.occupancy(inst)
        if i not in accessible(inst, st, occ, access, tp):
            raise PlanError("not_accessible", "block %d not accessible" % i, idx)
        dist = reach(inst, st, occ, i)
        _, _, w, h, _ = inst.blocks[i]
        d_claim = a.get("d")
        if d_claim is not None and not _is_int(d_claim):
            raise PlanError("bad_action", "d must be an integer", idx)
        if a.get("tr"):
            if not tr_on:
                raise PlanError("tr_not_allowed", "TR disabled", idx)
            if i == 0:
                raise PlanError("tr_target", "TR of the target", idx)
            ds = [d for (px, _), d in dist.items() if px + w == W]
            if not ds:
                raise PlanError("tr_unreachable", "no path to the exit column", idx)
            d = min(ds)
            if d_claim is not None and d_claim != d:
                raise PlanError("bad_distance", "d=%s, shortest %d" % (d_claim, d), idx)
            del st.pos[i]
            st.last = None
            K += 2
            D += d
        else:
            to = a.get("to")
            if not (isinstance(to, (list, tuple)) and len(to) == 2 and all(_is_int(v) for v in to)):
                raise PlanError("bad_action", "relocation needs to=[x, y]", idx)
            nx, ny = to
            if nx < 0 or ny < 0 or nx + w > inst.W or ny + h > inst.H:
                raise PlanError("dest_outside", "to=%s" % (to,), idx)
            if (nx, ny) == st.pos[i]:
                raise PlanError("same_position", "to=%s" % (to,), idx)
            if any(occ.get(c, i) != i for c in _cells(nx, ny, w, h)):
                raise PlanError("dest_occupied", "to=%s" % (to,), idx)
            if (nx, ny) not in dist:
                raise PlanError("dest_unreachable", "to=%s" % (to,), idx)
            d = dist[(nx, ny)]
            if d_claim is not None and d_claim != d:
                raise PlanError("bad_distance", "d=%s, shortest %d" % (d_claim, d), idx)
            st.pos[i] = (nx, ny)
            st.last = i
            K += 1
            D += d
        if _at_exit(inst, st, 0) and idx != len(actions) - 1:
            raise PlanError("goal_before_end", "target at the exit after action %d" % idx, idx)
    if not _at_exit(inst, st, 0):
        raise PlanError("not_solved", "target not at the exit at the end")
    return K, D


def _at_exit(inst, st, i):
    return st.pos[i][0] + inst.blocks[i][2] == inst.W


def _check_claims(plan, K, D, J, lb):
    if D >= M:
        raise PlanError("d_too_large", "D=%d >= M" % D)
    for name, v in (("K", K), ("D", D), ("J", J)):
        if name in plan and plan[name] is not None and plan[name] != v:
            raise PlanError("claim_mismatch", "%s claimed %s, replay %d" % (name, plan[name], v))
    claim = plan.get("claim")
    if claim not in (None, "optimal", "feasible"):
        raise PlanError("bad_plan", "claim %r" % (claim,))
    if claim == "optimal" and K > K_OPTIMAL_MAX:
        raise PlanError("k_over_50", "K=%d for a plan claimed optimal" % K)
    if lb is not None and J < lb:
        raise PlanError("below_lb", "J=%d is below the lower bound %s" % (J, lb))


def instance_path(root, plan):
    for k in ("set", "grid", "yor", "id"):
        if plan.get(k) is None:
            raise PlanError("bad_plan", "plan lacks %s" % k)
    pid = plan["id"]
    return os.path.join(root, "instances", str(plan["set"]), str(plan["grid"]), "YOR%s" % plan["yor"],
                        "problem_%s" % pid, "problem_%s.txt" % pid)


def load_plans(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        text = f.read()
    base = path[:-3] if path.endswith(".gz") else path
    if base.endswith(".json"):
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def load_lb(path):
    lbs = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            r = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            pid = r.get("id", r.get("pid"))
            lb = r.get("lb", r.get("lower_bound"))
            if pid in (None, "") or lb in (None, ""):
                continue
            tp = r.get("tp")
            lbs[(r.get("set") or None, r["grid"], r["yor"], int(pid), None if not tp else str(parse_tp(tp)))] = float(lb)
    return lbs


def _lb_for(lbs, plan):
    if not lbs:
        return None
    try:
        tp = str(parse_tp(plan.get("tp")))
        base = (plan["grid"], str(plan["yor"]), int(plan["id"]))
    except (PlanError, KeyError, TypeError, ValueError):
        return None
    for s in (plan.get("set"), None):
        for t in (tp, None):
            if (s,) + base + (t,) in lbs:
                return lbs[(s,) + base + (t,)]
    return None


def validate_plan(plan, root, lbs=None, cache=None):
    cache = {} if cache is None else cache
    try:
        p = instance_path(root, plan)
        if p not in cache:
            cache[p] = load_instance(p)
        inst = cache[p]
    except PlanError as e:
        return Result(False, e.code, None, e.msg)
    except (OSError, ValueError) as e:
        return Result(False, "no_instance", None, str(e))
    return replay(plan, inst, _lb_for(lbs, plan))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plans")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--lb_csv")
    args = ap.parse_args(argv)
    lbs = load_lb(args.lb_csv) if args.lb_csv else None
    n = bad = 0
    cache = {}
    for n, plan in enumerate(load_plans(args.plans), 1):
        r = validate_plan(plan, args.root, lbs, cache)
        if not r.ok:
            bad += 1
            print("FAIL %s/%s/YOR%s/%s tp=%s %s: %s (action %s)" % (
                plan.get("set"), plan.get("grid"), plan.get("yor"), plan.get("id"), plan.get("tp"), r.code, r.msg,
                r.index))
    print("%d plans, %d failed" % (n, bad))
    return 0 if bad == 0 and n > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

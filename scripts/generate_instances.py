"""Generate and verify the development and test instance sets.

    python scripts/generate_instances.py --verify      # compare file digests with the manifest
    python scripts/generate_instances.py               # generate instances/{dev,test}/ with manifest and lock

Sets: 8 block sizes (1x2, 2x1, 2x2, 3x1, 1x3, 3x2, 2x3, 3x3; also for the target); only instances certified feasible
at TP = 400 t (TR on, TI on) are kept (psrp.feasibility.classify gives feasible_peel or feasible_search;
infeasible and undecided ones are redrawn; node cap 30,000). Feasibility is monotone in TP, so they are feasible
at TP 600 and infinity too. dev has 100 instances per domain, test 1000; each grid and set has its own seed.
The test set is locked (LOCKED.json).

Reproduction is per set: one random.seed per grid, YOR 0.3, 0.5, 0.7 generated in that order. Changing the
accepted count of an earlier YOR changes the later candidate stream. Changing the generator code (BLOCK_SIZES,
_is_trivial, acceptance, node cap) gives a different set.
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psrp.feasibility import classify, DEFAULT_NODE_CAP   # noqa: E402
from psrp.problem_generator import ProblemGenerator       # noqa: E402
from psrp.problem_loader import load_problem              # noqa: E402

OUT = "instances"
RELEASE_BLOCK_SIZES = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]
GRIDS = [(10, 10), (15, 10), (20, 10)]
YORS = [0.3, 0.5, 0.7]
SETS = {"dev": {"n": 100, "seed": {"10X10": 1001, "15X10": 1002, "20X10": 1003}},
        "test": {"n": 1000, "seed": {"10X10": 2001, "15X10": 2002, "20X10": 2003}}}
FEAS_TP = 400
# Node cap raised from 3,000 to 30,000 before any evaluation: some candidates discarded at the old cap were
# certified feasible (up to 26,389 expansions) or infeasible.
NODE_CAP = 30000
REVISION = {"revision": 2, "history": [
    {"revision": 1, "date": "2026-10-01", "node_cap": DEFAULT_NODE_CAP},
    {"revision": 2, "date": "2026-10-02", "node_cap": 30000,
     "note": ("Node cap 3,000 -> 30,000, before the test set was evaluated; only verdicts changed, seeds are the same. "
              "Domains changed relative to revision 1: dev 20X10 YOR0.7 (2 new instances), test 15X10 YOR0.7 (3), "
              "test 20X10 YOR0.5 (1), test 20X10 YOR0.7 (439, all indices changed: one more acceptance at YOR0.5 of "
              "the same grid shifted the YOR0.7 candidate stream). The other 14 domains are identical.")}]}
LABEL_CACHE = {}   # layout hash -> verdict; filled by --label_cache (inherited by Pool via fork); affects speed only


def layout_key(gw, gh, blocks):
    s = f"{gw}x{gh}|" + "|".join(f"{b.x},{b.y},{b.w},{b.h},{float(b.weight):.2f},{int(b.is_target)}" for b in blocks)
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def _accept_factory(gw, gh, accepted_labels):
    def accept(blocks):
        label = LABEL_CACHE.get(layout_key(gw, gh, blocks)) if LABEL_CACHE else None
        if label is None:
            label, _ = classify(blocks, gw, gh, FEAS_TP, ti_enabled=True, node_cap=NODE_CAP)
        else:
            accepted_labels["_cache_hits"] = accepted_labels.get("_cache_hits", 0) + 1
        if label.startswith("feasible"):
            accepted_labels[label] = accepted_labels.get(label, 0) + 1
            return True, label
        return False, label
    return accept


def gen_grid(args):
    set_name, gw, gh = args
    key = f"{gw}X{gh}"
    random.seed(SETS[set_name]["seed"][key])
    stats = {}
    for yor in YORS:
        root = os.path.join(ROOT, OUT, set_name, key, f"YOR{yor}")
        accepted = {}
        gen = ProblemGenerator(gw, gh, yor, save_images=False, output_root=root,
                               block_sizes=RELEASE_BLOCK_SIZES, target_sizes=RELEASE_BLOCK_SIZES,
                               accept_fn=_accept_factory(gw, gh, accepted))
        with contextlib.redirect_stdout(io.StringIO()):
            gen.generate(SETS[set_name]["n"])
        hits = accepted.pop("_cache_hits", 0)
        stats[f"YOR{yor}"] = {"accepted": accepted, "rejected": dict(gen.reject_counts), "label_cache_hits": hits}
        print(f"[{set_name} {key} YOR{yor}] accepted {accepted} / rejected {gen.reject_counts}", flush=True)
    # save stats after each grid so finished grids survive an interruption
    sd = os.path.join(ROOT, OUT, "_gen_stats")
    os.makedirs(sd, exist_ok=True)
    json.dump(stats, open(os.path.join(sd, f"{set_name}_{key}.json"), "w"), ensure_ascii=False, indent=1)
    return set_name, key, stats


def files_of(set_name, key, yor, n):
    return [os.path.join(ROOT, OUT, set_name, key, f"YOR{yor}", f"problem_{i}", f"problem_{i}.txt") for i in range(1, n + 1)]


def sha_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def layout_sig(path):
    W, H, blocks = load_problem(path)
    t = blocks[0]
    return (W, H, (t.x, t.y, t.w, t.h), tuple(sorted((b.x, b.y, b.w, b.h) for b in blocks[1:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default=None, help="generate only some grids from scratch, e.g. 'test:20X10,dev:10X10'")
    ap.add_argument("--manifest_only", action="store_true", help="write the manifest and lock from _gen_stats/ and the files without generating")
    ap.add_argument("--label_cache", default=None, help="label cache file (labels_cap<N>.jsonl, N = node cap) with precomputed verdicts; speeds up generation, same result")
    a = ap.parse_args()
    cache_info = None
    if a.label_cache:
        for line in open(a.label_cache):
            r = json.loads(line)
            if r.get("cap") == NODE_CAP and r.get("status") == "done":
                LABEL_CACHE[r["key"]] = r["label"]      # the last record of a layout wins
            elif r.get("cap") == NODE_CAP and r["key"] in LABEL_CACHE and r.get("status") != "done":
                del LABEL_CACHE[r["key"]]
        cache_info = {"path": os.path.relpath(a.label_cache, ROOT), "entries": len(LABEL_CACHE),
                      "sha256": hashlib.sha256(open(a.label_cache, "rb").read()).hexdigest()}
        print(f"label cache: {len(LABEL_CACHE)} entries (cap {NODE_CAP})", flush=True)
    man_path = os.path.join(ROOT, OUT, "manifest.json")

    if a.verify:
        man = json.load(open(man_path))
        bad = 0
        for s, sv in man["sets"].items():
            for key, gv in sv["grids"].items():
                for yk, yv in gv["per_yor"].items():
                    got = sha_files(files_of(s, key, yk[3:], sv["n_per_yor"]))
                    ok = got == yv["sha256"]
                    bad += not ok
                    print(f"{s} {key} {yk}: {'OK' if ok else 'MISMATCH'}")
        print("all match" if not bad else f"{bad} mismatches")
        sys.exit(1 if bad else 0)

    tasks = [(s, gw, gh) for s in SETS for (gw, gh) in GRIDS]
    if a.only:
        want = {tuple(x.split(":")) for x in a.only.split(",")}
        tasks = [t for t in tasks if (t[0], f"{t[1]}X{t[2]}") in want]
    if not a.manifest_only:
        with Pool(min(a.jobs, len(tasks))) as pool:
            pool.map(gen_grid, tasks)
    sd = os.path.join(ROOT, OUT, "_gen_stats")
    results = []
    for s in SETS:
        for gw, gh in GRIDS:
            f = os.path.join(sd, f"{s}_{gw}X{gh}.json")
            if not os.path.exists(f):
                print(f"manifest deferred: no stats for {s} {gw}X{gh} (generation incomplete)")
                return
            results.append((s, f"{gw}X{gh}", json.load(open(f))))

    # duplicate layouts across dev and test
    sigs = {}
    for s in SETS:
        for gw, gh in GRIDS:
            for yor in YORS:
                for p in files_of(s, f"{gw}X{gh}", yor, SETS[s]["n"]):
                    sigs.setdefault(layout_sig(p), []).append(os.path.relpath(p, ROOT))
    dup_internal = sum(1 for v in sigs.values() if len(v) > 1)

    try:
        head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"], text=True).strip())
    except Exception:
        head, dirty = None, None
    man = {
        "dataset": OUT, "schema_version": 1,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_head": head, "git_dirty": dirty,
        "generator": {
            "module": "psrp.problem_generator.ProblemGenerator", "block_sizes": RELEASE_BLOCK_SIZES, "target_sizes": RELEASE_BLOCK_SIZES,
            "weight": "obstacle = area × U(50, 100) t, target = 1 t", "target_x": "0 … ⌊W/2⌋", "trivial": "excluded",
            "accept": {"rule": "psrp.feasibility.classify ∈ {feasible_peel, feasible_search}",
                       "tp": FEAS_TP, "tr": True, "ti": True, "node_cap": NODE_CAP},
            "seed_scope": "one random.seed per grid and set; YOR 0.3, 0.5, 0.7 generated in that order",
        },
        "checks": {"duplicate_layouts": dup_internal},
        **REVISION, "label_cache": cache_info,
        "sets": {},
    }
    for s, key, stats in results:
        sv = man["sets"].setdefault(s, {"n_per_yor": SETS[s]["n"], "grids": {}})
        per = {}
        for yor in YORS:
            per[f"YOR{yor}"] = {"sha256": sha_files(files_of(s, key, yor, SETS[s]["n"])), **stats[f"YOR{yor}"]}
        sv["grids"][key] = {"seed": SETS[s]["seed"][key], "per_yor": per}
    json.dump(man, open(man_path, "w"), indent=1, ensure_ascii=False)
    lock = {"locked": True, "evaluation_performed": False, "created": man["created"],
            "revision": REVISION["revision"], "revision_note": REVISION["history"][-1].get("note"),
            "sha256_by_grid_yor": {k: {y: v["sha256"] for y, v in g["per_yor"].items()} for k, g in man["sets"]["test"]["grids"].items()},
            "rules": ["Do not use for training, configuration selection or hyperparameter tuning.",
                      "Do not edit files individually. If there is an error, regenerate the whole set as a new version.",
                      "Evaluate once, after all configurations are fixed. Afterwards set evaluation_performed=true and record the date."]}
    json.dump(lock, open(os.path.join(ROOT, OUT, "test", "LOCKED.json"), "w"), indent=1, ensure_ascii=False)
    print(f"Duplicate layouts: {dup_internal}")
    print(f"→ {man_path}")


if __name__ == "__main__":
    main()

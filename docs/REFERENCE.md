# Reference solutions

```
reference/<set>/reference_solutions.csv    one row per (instance, payload level)
reference/<set>/plans.jsonl.gz             the released plan of each row that has one (psrp-plan/1)
```

Coverage of the test set: the unrestricted level (`inf`) and the restricted level (`400`) for all 9,000 instances,
and `600` for instances 1-300 of every domain (2,700). The development set has the same structure for its 900
instances.

## How they were obtained

1. **Baseline runs** (`results/<set>/baseline_runs.jsonl.gz`), 300 s limit and 12 GiB memory cap per task. A*,
   WA*(1.05, 1.2, 1.5, 2), GBFS and MBP-R on every instance at the unrestricted level; A*, WA*(1.05), GBFS and MBP-R
   on instances 1-300 of every domain at 600 t and 400 t; A* on the remaining instances at 400 t, and WA*(1.05)
   where A* returned no plan.
2. **Reference runs.** Every (instance, level) pair that A* did not close in the baseline runs was run again with A*
   without a time limit, up to a 24 GiB memory cap (`results/<set>/reference_runs.jsonl.gz`). A* is deterministic,
   so an instance closed in the baseline run needs no reference run. A level that leaves the same blocks unmovable
   as another level has the same search, and the two share one run (`run_level`).
3. **Certificates.** Each row receives one of two certificates.
   - `optimal`: A* returned a plan. Its cost `J_opt` is the optimum `C*`; the released plan is that A* plan, with
     `K <= 50` and `D < M`, so it is also lexicographically optimal (fewest moves, then shortest distance).
   - `open`: the reference run reached the memory cap. The row gives a lower bound `lb <= C*` with the number of
     expansions `lb_expansions` at which A* observed it, and the cheapest plan returned by any method at that level
     in the baseline runs (no plan if none returned one). The plan is *move-certified* if `floor(lb / M) = plan_K`:
     no plan uses fewer moves.

*Open* describes the released implementation and memory cap, not the instance. A plan whose cost equals `lb` is
optimal.

Every released plan passes the validator:

```
python -m psrp.validate reference/test/plans.jsonl.gz --lb_csv reference/test/reference_solutions.csv
```

## Columns of `reference_solutions.csv`

| Column | Meaning |
|---|---|
| `set`, `grid`, `yor`, `id` | instance |
| `instance_sha256` | SHA-256 of the instance file |
| `tp` | payload level: `inf`, `600` or `400` |
| `stratum` | difficulty stratum of the instance (same at every level): A* expansions in the baseline run at the unrestricted level, `S1` (at most 5), `S2` (6-50), `S3` (51-500), `S4` (more than 500); `open_300s` if A* returned no plan within the baseline run. A plan returned shortly after 300 s counts by its expansions. |
| `certificate` | `optimal` or `open` |
| `J_opt`, `K_opt`, `D_opt` | optimal cost, moves and distance (optimal rows) |
| `lb` | lower bound on `C*` (`= J_opt` for optimal rows) |
| `lb_source` | run that gave `lb` |
| `lb_expansions` | expansions of that run when it stopped (open rows); see below |
| `plan_J`, `plan_K`, `plan_D` | cost, moves and distance of the released plan (empty if there is none) |
| `plan_method` | method that produced the released plan: `A*`, `A* (reference run)`, `WA*(w)`, `GBFS`, `MBP-R` |
| `plan_id` | key of the plan in `plans.jsonl.gz` |
| `move_certified` | open rows with a plan: `True` if `floor(lb / M) = plan_K` |
| `decided_by` | `baseline` or `reference`: the run whose outcome gives the certificate |
| `run_level` | payload level at which that run was made (differs from `tp` when two levels share a run) |
| `astar_baseline_outcome` | A* in the baseline run: `solved`, `solved_after_limit` (plan returned shortly after 300 s), `time_limit`, `memory_cap` |
| `reference_outcome` | reference run: `solved`, `memory_cap`, or `not_run` (closed in the baseline run) |
| `expansions`, `generated`, `h_evals`, `reinsertions` | effort counts of the deciding run (expansions, generated nodes, heuristic evaluations, re-insertions of nodes whose deferred key grew) |
| `peak_rss_mb` | peak resident memory of the deciding run |
| `mem_cap_gib` | memory cap of the deciding run (12 baseline, 24 reference) |
| `code_version` | version of the released code that the runs correspond to |

Times are not part of the reference solutions, because they depend on the machine; the time of every test-set run
is in `results/test/`. The development-set rows carry no times, so `solved_after_limit` is not distinguished there (it
applies to one A* task at 400 t, listed as `solved`).

## Re-checking a lower bound

For an open row, A* observes a smallest OPEN key of at least `lb` at every expansion after the first
`lb_expansions`. The released A* reproduces the bound deterministically:

```
python scripts/check_lower_bound.py --set test --grid 20X10 --yor 0.7 --id 5 --tp inf
```

The run stops after `lb_expansions` expansions and needs about as much memory as the reference run.

## Updates

Better plans and bounds for open instances are welcome (see [USAGE_POLICY.md](USAGE_POLICY.md), rule 6). An accepted
improvement is validated, recorded in [CHANGELOG.md](../CHANGELOG.md) and released as a minor version; the
instances never change.

# Run results

```
results/<set>/<name>.jsonl.gz     one JSON row per task (gzip)
results/<set>/<name>.meta.json    run conditions: description, machine, and every runner invocation with its arguments
results/<set>/task_lists/*.json   instance lists used by the runs ({"10X10": {"0.3": [1, 2, ...]}, ...})
```

A *task* is one method on one instance at one payload level, solved once in a fresh process, and has one row. The
runner reruns a task whose outcome is invalid (for example a process killed by the operating system) and appends the
new row; `psrp.analysis` keeps the last row of each task. The released files contain no such reruns.

## Files of the test set

| File | Rows | Content | Limits |
|---|---:|---|---|
| `baseline_runs` | 92,052 | A*, WA*(1.05, 1.2, 1.5, 2), GBFS, MBP-R on all instances at `inf`; A*, WA*(1.05), GBFS, MBP-R on instances 1-300 at `600` and `400`; A* on instances 301-1000 at `400`, and WA*(1.05) where A* failed | 300 s, 12 GiB |
| `reference_runs` | 3,080 | A* on every (instance, level) pair not closed by A* in the baseline runs | none, 24 GiB |
| `ablation_runs` | 6,188 | acceleration ladder on instances 1-200 that A* solved (table below) | 300 s, 12 GiB |
| `weak_heuristic_runs` | 2,000 | A* with `h_0` (`astar_h0`) and with `h = 0` (`astar_zero`), instances 1-200 of 10X10 (all rates) and 15X10 (0.3, 0.5) | 60 s, 12 GiB |
| `calibration_solo_runs` | 30 | A* on 15 instances each of S3 and S4, one task at a time | 300 s, 12 GiB |
| `calibration_repeat_runs` | 90 | the same tasks three times (`rep` 0-2) under the standard placement | 300 s, 12 GiB |
| `h_residuals` | 27,686 | residual `h* - h` at every state of the A* plans at `inf` (`kind` `path`), and the root bound `lb - h(s_0)` of instances A* left open at 300 s (`kind` `root_lb`) | - |

Acceleration ladder (`ablation_runs`); variant (iv) is A* itself, from `baseline_runs`:

| Variant | `algo` | Evaluation of successors | Key of an unevaluated node | Computation of `h` |
|---|---|---|---|---|
| (i) | `astar_eager_lg` | eager | - | Dijkstra |
| (ii) | `astar_lb_lg` | deferred | generic bound `max(0, h(s) - c(s, s'))` | Dijkstra |
| (iii) | `astar_lg` | deferred | tight bound | Dijkstra |
| (iv) | `astar` | deferred | tight bound | dominance-pruned |
| (v) | `astar_eager` | eager | - | dominance-pruned |

Task lists: `restricted_1-300` (instances 1-300 at `600` and `400`), `restricted_astar_301-1000` (A* at `400`),
`restricted_wa105_astar_unsolved` (WA*(1.05) at `400` where A* returned no plan), `reference_<level>`, `ablation`,
`weak_heuristics` and `calibration`. They were built with `scripts/make_task_lists.py` and `scripts/run_tools.py`
from the baseline runs.

## Files of the development set

`baseline_runs` (13,500 rows) and `reference_runs` (342 rows) with the same methods, levels and limits on the 900
development instances (`600` and `400` on instances 1-100, that is, all of them). Task lists: `all` (every
instance) and `reference_<level>`. The development runs were made with many tasks at a time
on both processors, so their times are not comparable; the time and load fields are removed from these rows (see
below). Outcomes, plans, effort counts and lower bounds do not depend on the placement.

## Files of the general-yard examples

`results/general_yards/astar_runs` (120 rows): A* at `inf` with a 300 s limit and 12 GiB on the 120 instances of
`examples/general_yards/` (`set` is `gen`, `grid` the condition `Le2` or `S1`), under the placement of the test set.
They are not part of the benchmark; see [examples/general_yards/README.md](../examples/general_yards/README.md).

## Run conditions

All runs used one server with two Intel Xeon Silver 4510 processors (12 cores each, two hardware threads per core,
up to 4.1 GHz) and 125 GiB of memory in two NUMA nodes, under Ubuntu 24.04.3 LTS, with CPython 3.13.5. The solvers
are single-threaded.

Test set: four tasks ran at a time, each in a fresh process pinned to its own physical core of one processor, with
the hardware-thread sibling of every measurement core idle. A task started only if four memory caps fitted into the
free memory. The memory cap stops a task when its resident memory exceeds the cap. In the reference runs two of the
four tasks drew their memory preferentially from the second NUMA node (`mem_node`). The `.meta.json` files give the
full runner arguments of every invocation, including resumed ones.

Reference runs at `inf`: 135 tasks ran with a 7,200 s time limit (`max_time` 7200 in the row) before the limit was
removed; none of them reached it (all ended solved or at the memory cap), so they are the same as runs without a
limit.

## Row fields

| Field | Meaning |
|---|---|
| `set`, `grid`, `yor`, `pid` | instance (`pid` is the instance number `id`) |
| `algo` | method: `astar`, `wa_<w>` (WA* with weight `w`), `gbfs`, `mbpr`, and the variants above |
| `tp`, `tr`, `access` | payload level, TR available (always true), access rule (always `last`) |
| `file_sha` | first 16 hexadecimal digits of the SHA-256 of the instance file |
| `rep` | repetition (0; 0-2 in `calibration_repeat_runs`) |
| `M` | 10,000 |
| `hd_impl`, `h_mode` | implementation of the heuristic (`dom` dominance-pruned, `legacy` Dijkstra) and heuristic (`hd` relaxation heuristic, `h0`, `zero`) |
| `status` | `solved`; `time_limit`, or `hd_timeout` (the limit was reached inside a heuristic evaluation); `mem_limit` (memory cap); `stuck_no_space`, `stuck_no_move` (MBP-R stopped without a plan) |
| `moves`, `dist`, `J`, `n_tr`, `dist_lt_M` | `K`, `D`, `J = M K + D`, number of TRs, `D < M` (solved rows) |
| `path` | the plan (see [FORMAT.md](FORMAT.md)) |
| `lb_raw` | unsolved A* and WA*(w) rows: smallest OPEN key when the task stopped; `lb_raw / w` is a lower bound on `C*` |
| `nodes`, `generated`, `hd_calls`, `requeued` | expansions, generated nodes, heuristic evaluations, re-insertions |
| `peak_rss_mb` | peak resident memory |
| `checkpoints` | progress records `{t, elapsed, nodes, hd_calls, generated, open_min_key}` at 1, 10, 30, 60, 120, 300 s (60 s runs: up to 60 s), and every 600 s in the reference runs |
| `reused_from` | `{"tp": level}`: the task was not run; its result is that of the same method at that level, which leaves the same blocks unmovable |
| `n_obs`, `n_reloc`, `cleared`, `stuck_ti_reachable` | MBP-R: obstacles on its route, relocations, obstacles cleared before it stopped, whether a stuck block was accessible |
| `max_time`, `mem_gb` | reference runs: time limit (0 = none) and memory cap |
| `solve_s`, `elapsed_s`, `hd_time` | test set and general yards only: time to the plan, wall-clock time of the task, time in heuristic evaluations (s) |
| `load_start`, `load_end`, `loadavg_start`, `loadavg_end`, `sibling_busy` | test set and general yards only: system load average at the start and end of the task, busy fraction of the hardware-thread sibling |
| `core`, `phys_core`, `socket`, `numa_node`, `siblings`, `sibling_idle_by_construction`, `n_running`, `mem_node`, `mempolicy_local`, `mempolicy` | placement: logical CPU, physical core, processor, NUMA node, sibling CPUs, number of tasks running (this one included) when the task started, NUMA node and policy of its memory |

`h_residuals` rows: `kind` (`path` or `root_lb`), `i` (state index along the plan, 0 = initial state), `g`,
`g_moves`, `g_dist` (cost so far), `C_star`, `h`, `h_star = C_star - g`, `residual = h_star - h` and
`residual_moves = floor(residual / M)`, `K_rem` (moves left), `move_type`, `admissible` (`h <= h_star`); for
`root_lb`, `lb`, `lb_src` and `residual = lb - h(s_0)` as a lower bound on the root residual.

## Reproducing the statistics

```
python -m psrp.analysis --in results/test/baseline_runs.jsonl.gz results/test/ablation_runs.jsonl.gz \
    results/test/weak_heuristic_runs.jsonl.gz --residuals results/test/h_residuals.jsonl.gz \
    --ref_in results/test/reference_runs.jsonl.gz --n_boot 10000 --seed 20261015 --replay all --out_dir runs/stats
python -m psrp.analysis --in results/dev/baseline_runs.jsonl.gz --ref_in results/dev/reference_runs.jsonl.gz \
    --n_boot 10000 --seed 20261015 --replay all --out_dir runs/stats_dev
```

The development-set rows carry no times, so a solved row counts as solved at the time limit of its run only: solve
rates below 300 s and comparisons of times are reported as `no times`, and the A* task at 400 t that returned its
plan shortly after 300 s counts as solved within 300 s.

The time limit, checkpoints and task lists of each input are read from its `.meta.json`. The command replays
every plan, runs the integrity checks (missing rows against the task lists, duplicates, costs, bounds)
and writes the tables of the paper (solve rates by time limit and expansion budget, quality against `C*`, paired
tests with Holm correction, effort by stratum, residuals, payload effect, open-instance gaps) to `runs/stats/`. It
runs from the repository root in about five minutes.

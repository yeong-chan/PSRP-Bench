# Reproducibility

Everything released can be checked or rebuilt from the repository. All commands run from the repository root.

## Environment

The solvers and the validator are pure Python; the analysis uses numpy, pandas and scipy. The released runs used
CPython 3.13.5 on Ubuntu 24.04.3 LTS. The runner's placement options (core pinning, NUMA memory policy) need Linux.

```
pip install -e ".[test]"
python scripts/run_tests.py           # all test modules, about 5 minutes
python scripts/verify_release.py      # digests, checksums and validation of every released plan, about a minute
```

## Instances

```
python scripts/generate_instances.py --verify
```

recomputes the 18 domain digests and compares them with `instances/manifest.json`. To regenerate both sets from
their seeds, work in a separate clone, because generation overwrites `instances/`:

```
python scripts/generate_instances.py --label_cache instances/_gen_stats/label_cache_cap30000.jsonl
git checkout -- instances/manifest.json instances/test/LOCKED.json
python scripts/generate_instances.py --verify          # all match
```

With the label cache, which holds the verdicts of the expensive certifications, regeneration takes about two
minutes with six processes; the result is the same without it, only slower.

## Runs

The `.meta.json` file next to each result file lists every runner invocation with its arguments. The test-set runs
correspond to the following commands; `COMMON` stands for the options shared by all of them:

```
COMMON="--set test --allow_test --access last --tr on --M 10000 --rerun_invalid --save_path \
        --layout physical --sockets 0 --per_socket 4 --max_concurrent 4 --admission on --mem_gb 12 \
        --checkpoints 1,10,30,60,120,300"
L=results/test/task_lists

# baseline runs (results/test/baseline_runs)
python -m psrp.runner $COMMON --algos astar,wa_1.05,wa_1.2,wa_1.5,wa_2,gbfs,mbpr --tps inf --max_time 300 --out_dir runs/baseline
python -m psrp.runner $COMMON --pids_file $L/restricted_1-300.json --algos astar,wa_1.05,gbfs,mbpr --tps inf,600,400 \
    --max_time 300 --out_dir runs/baseline
python -m psrp.runner $COMMON --pids_file $L/restricted_astar_301-1000.json --algos astar --tps 400 --max_time 300 \
    --out_dir runs/baseline
python -m psrp.runner $COMMON --pids_file $L/restricted_wa105_astar_unsolved.json --algos wa_1.05 --tps 400 \
    --max_time 300 --out_dir runs/baseline

# reference runs (results/test/reference_runs): no time limit, 24 GiB, progress every 600 s
for tp in inf 600 400; do
  python -m psrp.runner $COMMON --pids_file $L/reference_$tp.json --algos astar --tps $tp --max_time 0 --mem_gb 24 \
      --checkpoint_every 600 --mem_nodes 0,0,1,1 --out_dir runs/reference
done

# acceleration ladder, weak heuristics, timing calibration
python -m psrp.runner $COMMON --pids_file $L/ablation.json --algos astar_eager_lg,astar_lb_lg,astar_lg,astar_eager \
    --tps inf --max_time 300 --out_dir runs/ablation
python -m psrp.runner $COMMON --pids_file $L/weak_heuristics.json --algos astar_h0,astar_zero --tps inf \
    --max_time 60 --checkpoints 1,10,30,60 --out_dir runs/weak_heuristics
python -m psrp.runner $COMMON --pids_file $L/calibration.json --algos astar --tps inf --max_time 300 \
    --per_socket 1 --max_concurrent 1 --out_dir runs/calibration_solo
python -m psrp.runner $COMMON --pids_file $L/calibration.json --algos astar --tps inf --max_time 300 \
    --repeat 3 --out_dir runs/calibration_repeat

# residuals of h along the A* plans
python -m psrp.h_residuals --in runs/baseline/results.jsonl --set test --allow_test --access last --algo astar \
    --tps inf --jobs 4 --out runs/h_residuals/residuals.jsonl
```

The development-set runs used the same methods, levels and limits with `--set dev`, the task lists in
`results/dev/task_lists/` and up to 22 tasks at a time; their exact arguments are in `results/dev/*.meta.json`.

The runner appends to `<out_dir>/results.jsonl` and skips tasks already finished there, so an interrupted run is
resumed with the same command. A task that differs from another only in a payload level that leaves the same blocks
unmovable is solved once and copied (`reused_from`). The task lists were built from the baseline runs:

```
python scripts/make_task_lists.py first --set test --n 300 --out $L/restricted_1-300.json
python scripts/make_task_lists.py rest --set test --from 301 --out $L/restricted_astar_301-1000.json
python scripts/run_tools.py unsolved-pids --res runs/baseline/results.jsonl --algo astar --tp 400 \
    --out $L/restricted_wa105_astar_unsolved.json
for tp in inf 600 400; do
  python scripts/run_tools.py unsolved-pids --res runs/baseline/results.jsonl --algo astar --tp $tp --out $L/reference_$tp.json
done
python scripts/make_task_lists.py ablation --set test --n 200 --main_dir runs/baseline --out $L/ablation.json
python scripts/make_task_lists.py first --set test --n 200 --domains 10X10:0.3,10X10:0.5,10X10:0.7,15X10:0.3,15X10:0.5 \
    --out $L/weak_heuristics.json
python scripts/make_task_lists.py calibration --set test --per_stratum 15 --seed 20261015 --main_dir runs/baseline \
    --out $L/calibration.json
```

A* is deterministic: on the same instance and level it expands the same states and returns the same plan on any
machine, so outcomes, plans, effort counts and lower bounds reproduce exactly; only times and, near the limits,
whether a task finishes within 300 s or 12 GiB depend on the machine. The public code was checked against the
released rows by re-solving 405 test-set tasks (27 instances, all methods and levels): status, plan, costs, effort
counts and bounds were identical in every task.

## General-yard examples

```
python scripts/generate_general_yards.py --verify --out examples/general_yards
python -m psrp.runner --set gen --grids Le2,S1 --yors 0.5,0.7 --algos astar --tps inf --access last --M 10000 \
    --max_time 300 --save_path --layout physical --sockets 0 --per_socket 4 --mem_gb 12 \
    --checkpoints 1,10,30,60,120,300 --out_dir runs/general_yards_astar
```

The first command checks the digests of the released files, the second reruns the A* runs of
`results/general_yards/`; regeneration is described in [examples/general_yards/README.md](../examples/general_yards/README.md).

## Statistics and reference solutions

```
python -m psrp.analysis --in results/test/baseline_runs.jsonl.gz results/test/ablation_runs.jsonl.gz \
    results/test/weak_heuristic_runs.jsonl.gz --residuals results/test/h_residuals.jsonl.gz \
    --ref_in results/test/reference_runs.jsonl.gz --n_boot 10000 --seed 20261015 --replay all --out_dir runs/stats
python scripts/export_reference.py --set test --out_dir runs/reference_export
python -m psrp.validate runs/reference_export/plans.jsonl.gz --lb_csv runs/reference_export/reference_solutions.csv
```

The first command writes the statistical tables of the paper from the released rows; the second rebuilds
`reference/test/` byte for byte (`python scripts/verify_release.py --full` checks this). A lower bound of an open
instance is re-checked with `scripts/check_lower_bound.py` ([REFERENCE.md](REFERENCE.md)).

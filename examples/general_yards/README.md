# General-yard examples

120 instances on yards and blocks outside the benchmark family, and the A* runs on them
(`results/general_yards/astar_runs.jsonl.gz`). They show that the problem model, the solvers and the runner handle
non-rectangular yards, several exits and non-rectangular blocks. They are **not part of the benchmark**: there are no
reference solutions, no difficulty strata and no test-set rules for them.

## Conditions

| Condition | Yard | Exits (gates) | Blocks | Instances |
|---|---|---|---|---|
| `Le2` | L-shaped: 15 x 10 bounding box without the 10 x 5 notch at columns 0-9, rows 5-9 (100 usable cells) | `S`: row 9, columns 10-14, leaving downward; `W`: column 0, rows 0-4, leaving left | rectangular, the eight benchmark footprints | 30 at YOR 0.5, 30 at YOR 0.7 |
| `S1` | 10 x 10 rectangle | `E`: column 9, leaving right | the eight benchmark boxes; every block with `w, h >= 2` (target included) takes a polyomino shape: its box minus one rectangular corner notch or minus two one-cell corners | 30 at YOR 0.5, 30 at YOR 0.7 |

```
<condition>/YOR<rate>/problem_<i>/problem_<i>.txt      i = 1..30
manifest.json                                          digests, generator settings and acceptance counts
```

Weights follow the benchmark rule: an obstacle weighs its number of cells times U(50, 100) t, the target 1 t. An
instance was accepted if the target cannot reach an exit in one move (counting every gate of the family: for the L
yard also two inner gates on the edges of the notch, for `S1` also the bottom side) and the instance is feasible at 400 t (L
yard: with gate `S` alone and with the inner bottom gate alone; `S1`: with gate `E`). The L yard places the target
uniformly over the usable cells; in `S1` its left column is at most 5, as in the benchmark.

## File format

The general format extends the benchmark format ([docs/FORMAT.md](../../docs/FORMAT.md)) with optional lines and an
optional field; a file without them is an ordinary instance:

```
15 10 1                        W H 1 (bounding box)
@blocked 0 5 9 5               unusable cells: columns x0..x1, rows y0..y1 (inclusive)
...
@gate S S 10 9 14 9            exit NAME, side (E, S, W or N), cells x0 y0 x1 y1 on the boundary
@gate W W 0 0 0 4
12 0 2 3 1.00                  block 0, the target
10 2 1 3 184.92                obstacles: x y w h weight
3 2 2 2 183.60 1011            optional 6th field: occupied cells of the w x h box, row by row
```

In the last line the box is 2 x 2 and `1011` means row 0 = `10`, row 1 = `11`: the block covers `(3,2)`, `(3,3)` and
`(4,3)`. A block leaves through a gate when its footprint touches the gate and every footprint cell, moved straight
in the gate's direction, leaves the yard through a gate cell over free cells. TR and the access rule use the gates
in place of the exit column. Read these files with `psrp.problem_loader.load_instance`; the runner reads them with
`--set gen`, from this folder or from the folder in the environment variable `PSRP_GEN_ROOT`.

The plan validator `psrp.validate` covers the benchmark family only and rejects these files (`bad_instance`); the
plans of the runs are replayed with `psrp.analysis.replay_path`.

## Runs

`results/general_yards/astar_runs.jsonl.gz`: A* at the unrestricted payload level, access rule `last`, TR on,
`M = 10,000`, 300 s and 12 GiB per task, four tasks at a time on one processor; the run conditions are in
`astar_runs.meta.json` next to it and the row fields in [docs/RESULTS.md](../../docs/RESULTS.md).

| Condition | YOR | Solved | Not solved | `K` of the plans | Plans with a TR |
|---|---|---:|---|---|---:|
| `Le2` | 0.5 | 30 | - | 2-6 | 7 |
| `Le2` | 0.7 | 27 | 2 `time_limit`, 1 `hd_timeout` | 2-9 | 21 |
| `S1` | 0.5 | 30 | - | 2-7 | 7 |
| `S1` | 0.7 | 28 | 2 `time_limit` | 2-12 | 24 |

The article illustrates one instance per condition, the solved instance with the largest `K` (ties broken by the
larger number of expansions):

| Instance | Blocks | Plan | `K` | `D` | Expansions |
|---|---|---|---:|---:|---:|
| `Le2/YOR0.7/problem_25` | 21, target 2 x 3 | 1 TR through `S`, 6 relocations, target out through `S` | 9 | 31 | 5,127 |
| `S1/YOR0.7/problem_23` | 24, 8 of the 23 obstacles polyominoes, target 1 x 3 | 4 TRs, 3 relocations, target out through `E` | 12 | 27 | 63,970 |

## Reproducing

```
python scripts/generate_general_yards.py --verify --out examples/general_yards     # digests of the released files
python scripts/generate_general_yards.py --n 30                                    # regenerate into runs/general_yards
diff -r examples/general_yards/Le2 runs/general_yards/Le2 && diff -r examples/general_yards/S1 runs/general_yards/S1
python -m psrp.runner --set gen --grids Le2,S1 --yors 0.5,0.7 --algos astar --tps inf --access last --M 10000 \
    --max_time 300 --save_path --out_dir runs/general_yards_astar
```

Generation uses one random stream per family (seed 3002 for the L yard, 3003 for the polyomino blocks) and also
writes conditions that are not released (rectangular yards with one or two exits, the L yard with other gates).
Outcomes, plans and effort counts of A* do not depend on the machine; near the 300 s limit, whether a task finishes
does.

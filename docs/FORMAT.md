# File formats

## Instance files

```
instances/<set>/<grid>/YOR<rate>/problem_<i>/problem_<i>.txt
```

`<set>` is `dev` or `test`, `<grid>` is `10X10`, `15X10` or `20X10` (columns X rows), `<rate>` is `0.3`, `0.5` or
`0.7`, and `<i>` runs from 1 to 100 (dev) or 1 to 1000 (test). A grid and a rate form a *domain*.

Each file is plain text:

```
W H 1
x y w h weight        <- block 0, the target
x y w h weight        <- block 1
...
```

- `W` is the number of columns and `H` the number of rows; the third number is the number of targets (always 1).
- Each further line is one block: the column `x` and row `y` of its top-left cell, its width `w` (columns) and
  height `h` (rows), and its weight in tonnes with two decimals. The block covers columns `x .. x+w-1` and rows
  `y .. y+h-1`. Coordinates are 0-based.
- The exit is the right side of the yard; column `W-1` is the exit column. Rows are numbered from 0; the problem
  does not depend on their direction.
- The line order defines the block index: block 0 (the line after the header) is the target, blocks 1 to n-1 are
  obstacles. Plans refer to blocks by this index.
- The target weighs 1.00 t. At payload level `Q` a block is unmovable if its weight exceeds `Q` tonnes. The released
  levels are `inf` (unrestricted), `600` and `400` (restricted).
- The payload level and the access rule are parameters of an evaluation, not of the file.

Example, `instances/test/10X10/YOR0.5/problem_6/problem_6.txt`, with the occupied cells drawn by block index
(`T` = target, `a` = block 10, `b` = block 11):

```
10 10 1                    x: 0 1 2 3 4 5 6 7 8 9
1 2 3 3 1.00             y=0: 6 6 6 . . 4 4 4 . . |
4 4 2 3 427.33           y=1: 6 6 6 . . . . 8 8 8 |
7 9 3 1 245.50           y=2: b T T T . 7 7 8 8 8 |
0 6 2 1 194.64           y=3: b T T T . . . 8 8 8 |
5 0 3 1 165.52           y=4: b T T T 1 1 a . . . |
9 7 1 2 108.75           y=5: . . . . 1 1 a . . . |
0 0 3 2 516.09           y=6: 3 3 . . 1 1 . . . . |
5 2 2 1 139.89           y=7: . . . . 9 9 . . . 5 |
7 1 3 3 673.94           y=8: . . . . . . . . . 5 |
4 7 2 1 116.17           y=9: . . . . . . . 2 2 2 |
6 4 1 2 193.63                                  ^ exit column
0 2 1 3 238.24
```

At the restricted level (400 t) blocks 1, 6 and 8 are unmovable; at 600 t only block 8 is.

### Digests

The *domain digest* is the SHA-256 of the instance files of one domain concatenated in numbering order (1, 2, ...).
The digests of all 18 domains are in `instances/manifest.json`; those of the test set are also in
`instances/test/LOCKED.json`. `python scripts/generate_instances.py --verify` recomputes and compares them.

### General yards

`examples/general_yards/` holds instances on an L-shaped yard with two exits and with polyomino blocks, outside the
benchmark. Their files extend this format with `@blocked` and `@gate` lines and an optional shape field; see
[examples/general_yards/README.md](../examples/general_yards/README.md).

## Plan files (`psrp-plan/1`)

A plan is a JSON object. A `.json` file holds one plan or a list of plans; a `.jsonl` file holds one plan per line
and may be gzip-compressed (`.jsonl.gz`).

| Field | Required | Meaning |
|---|---|---|
| `format` | no | `"psrp-plan/1"` |
| `plan_id` | no | free identifier; released plans use `<set>/<grid>/YOR<rate>/<id>/<tp>` |
| `set`, `grid`, `yor`, `id` | yes | the instance, e.g. `"test"`, `"10X10"`, `"0.5"`, `6` |
| `instance_sha256` | no | SHA-256 of the instance file; checked if present |
| `tp` | yes | payload level: `"inf"` or tonnes, e.g. `"600"`, `"400"` |
| `tr` | no | whether temporary retrieval is available (default `true`; all released results use `true`) |
| `access` | yes | access rule: `"last"`, the rule of the benchmark (below) |
| `method` | no | free text |
| `actions` | yes | the actions in order (below) |
| `K`, `D`, `J` | no | claimed totals; checked if present |
| `claim` | no | `"optimal"` or `"feasible"`; a plan claimed optimal must have `K <= 50` |

Actions:

- *Relocation*: `{"block": i, "to": [x, y], "d": d}` moves block `i` so that its top-left cell is `(x, y)`.
- *Temporary retrieval (TR)*: `{"block": i, "tr": true, "d": d}` carries obstacle `i` to the nearest position at
  the exit column and out of the yard. The block does not return within the plan.
- `d` is the length of a shortest collision-free path of the block (unit steps, any number of turns; for a TR, to
  the nearest position whose right edge is on the exit column, 0 if the block is already there). It is optional
  and checked if present.
- Block indices are those of the instance file and do not change when a TR removes a block.
- The last action brings the target (block 0) to the exit column (`x + w = W`); no action may follow.

Totals: `K` = relocations + 2 x TRs, `D` = sum of `d`, `J = M K + D` with `M = 10000`.

The access rule `"last"`: before the first action and after every TR the transporter enters from the exit side, so it
can handle the blocks that border the free region connected to the exit column (or lie on the exit column). After a
relocation of block `b` it stands beside `b` and can handle the blocks that border the free cells around `b`, and also
those reachable from the exit if it can leave the yard from there. A block heavier than the payload level is never
handled. The validator also accepts `"exit"`, the stricter rule under which the transporter always enters from the
exit side; every plan valid under `"exit"` is valid under `"last"` at the same cost.

Example: the optimal plan of the instance above at the unrestricted level, from `reference/test/plans.jsonl.gz`:

```json
{"format": "psrp-plan/1", "plan_id": "test/10X10/YOR0.5/6/inf", "set": "test", "grid": "10X10", "yor": "0.5",
 "id": 6, "instance_sha256": "86a5ae32eb353f215f784e55a906f88d019476153b3d7eefc3f1de7611d2d63b", "tp": "inf",
 "tr": true, "access": "last", "method": "A*",
 "actions": [{"block": 10, "to": [6, 7], "d": 3},
             {"block": 1, "tr": true, "d": 4},
             {"block": 0, "to": [7, 4], "d": 8}],
 "K": 4, "D": 15, "J": 40015, "claim": "optimal"}
```

Block 10 moves three cells down, which opens a path from block 1 to the exit; block 1 is retrieved temporarily after
four cells (two moves); the target travels eight cells to the exit column. `K = 1 + 2 + 1 = 4`, `D = 3 + 4 + 8 = 15`.

## Validator

```
python -m psrp.validate PLANS.jsonl.gz [--lb_csv reference/test/reference_solutions.csv] [--root .]
```

The validator (`psrp/validate.py`, standard library only) implements the problem definition directly and shares no
code with the solvers. It replays every plan from the initial state and checks the payload level, the access rule,
collision-free shortest distances, the exit column for TRs and the target, the totals and `D < M`, `K <= 50` for a
plan claimed optimal and, with `--lb_csv`, that `J` is not below the released lower bound. It prints one line per
failed plan and exits with status 0 only if every plan passes. Failure codes:

| Code | Meaning |
|---|---|
| `missing_access`, `missing_tp`, `bad_plan`, `bad_action` | the plan does not state the rule or level, or is malformed |
| `no_instance`, `bad_instance`, `digest_mismatch` | the instance file is missing, malformed or differs from `instance_sha256` |
| `no_such_block`, `block_removed` | unknown block index, or a block already retrieved |
| `over_payload`, `target_unmovable` | the block is heavier than the payload level |
| `not_accessible` | the transporter cannot reach the block |
| `dest_outside`, `dest_occupied`, `same_position`, `dest_unreachable` | illegal destination |
| `tr_not_allowed`, `tr_target`, `tr_unreachable` | illegal TR |
| `bad_distance` | `d` differs from the shortest distance |
| `goal_before_end`, `not_solved` | the target reaches the exit before the last action, or not at all |
| `claim_mismatch`, `d_too_large`, `k_over_50`, `below_lb` | totals differ from the claim, `D >= M`, `K > 50` for a claimed optimum, `J` below the lower bound |

## Paths in run results

Rows of `results/<set>/*_runs.jsonl.gz` (and `results/general_yards/`) store a plan as `"path": [[block, x, y], ...]` with the same block indices;
a TR is `[block, -1, -1]`. `scripts/export_reference.py` converts these paths to `psrp-plan/1`.

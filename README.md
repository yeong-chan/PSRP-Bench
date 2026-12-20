# PSRP-Bench

A benchmark dataset with certified reference solutions for block retrieval in shipyard stockyards.

A target block must be brought to the exit side of a planar stockyard. The blocks that hem it in are relocated or
temporarily retrieved by a transporter that carries one block at a time, can handle only blocks within its payload
capacity, and can reach only blocks that border free space connected to where it stands. A plan is ranked by its
number of moves `K` and then by its total travel distance `D`, through the cost `J = M K + D` with `M = 10,000`.

<p align="center">
  <img src="docs/images/plan_animation.gif" width="760"
       alt="Optimal plan of a 10 x 10 development instance at 400 t, animated action by action">
</p>
<p align="center"><em>Optimal plan at the restricted payload level: one relocation, one temporary retrieval (TR,
two moves), then the retrieval of the target. Block numbers and cell coordinates are those of the instance and plan
files.</em></p>

The release contains:

- **9,900 instances**: a development set of 900 and a locked test set of 9,000, on three grids (10X10, 15X10, 20X10)
  and three occupancy rates (0.3, 0.5, 0.7), every one certified feasible at the restricted payload level;
- **reference solutions** for every instance and payload level (20,700 pairs in the test set): an optimal plan, or
  a lower bound with the best known plan;
- **every run** behind the reference solutions and the paper: A*, weighted A*, greedy best-first search and a
  rule-based baseline (MBP-R), with plans, effort counts, lower bounds and, for the test set, times;
- **general-yard examples**: 120 instances on an L-shaped yard with two exits and with polyomino blocks, outside the
  benchmark, with A* runs;
- **the code**: instance generator and certification, solvers, experiment runner, analysis, and an independent plan
  validator.

## Quick start

```
git clone https://github.com/yeong-chan/PSRP-Bench.git
cd PSRP-Bench
pip install -e ".[test]"
python scripts/verify_release.py            # digests, checksums, validation of every released plan
```

Solve an instance with the released A*:

```python
from psrp.problem_loader import load_instance
from psrp.runner import make_solver

W, H, blocks, yard = load_instance("instances/test/10X10/YOR0.5/problem_6/problem_6.txt")
solver, algo, lazy = make_solver("astar", W, H, M=10000)
path = solver.solve(blocks, algo=algo, transporter=float("inf"), temp_retrieve=True, ti_enabled=True,
                    node_limit=10**12, time_limit=300, lazy=lazy, access="last")
print(path[-1].move_count, path[-1].total_distance, solver.stats["nodes"])    # 4 15 437
```

Run methods on a set and validate plans:

```
python -m psrp.runner --set dev --algos astar,wa_1.05,gbfs,mbpr --tps inf,400 --max_time 300 --out_dir runs/my_run
python -m psrp.validate my_plans.jsonl --lb_csv reference/dev/reference_solutions.csv
```

## Benchmark at a glance

<p align="center">
  <img src="docs/images/benchmark_overview.png" width="760"
       alt="Instance 1 of each of the nine development domains, three grids by three occupancy rates">
</p>
<p align="center"><em>Instance 1 of each development domain. n: blocks, target included; K*: optimal number of
moves at 400 t.</em></p>

| Test set | Instances | Optimal | Open (lower bound and best known plan) |
|---|---:|---:|---:|
| unrestricted payload (`inf`) | 9,000 | 8,210 | 790 |
| 600 t (instances 1-300 of each domain) | 2,700 | 2,443 | 257 |
| restricted payload, 400 t | 9,000 | 7,837 | 1,163 |

Difficulty strata by A* expansions at the unrestricted level: S1 3,034, S2 1,821, S3 1,324, S4 1,582, open at 300 s
1,239.

## Repository layout

| Path | Content |
|---|---|
| `instances/` | instance files, `manifest.json` with domain digests and generator settings, `test/LOCKED.json` |
| `reference/<set>/` | `reference_solutions.csv` and `plans.jsonl.gz` |
| `results/<set>/` | run rows (`*.jsonl.gz`), run conditions (`*.meta.json`), task lists |
| `examples/general_yards/` | instances outside the benchmark (L-shaped yard, polyomino blocks); runs in `results/general_yards/` |
| `psrp/` | problem model and solvers (`game_state`, `access`, `solver`, `mbpr`), generator and certification (`problem_generator`, `feasibility`), runner, analysis, validator (`validate`) |
| `scripts/` | instance generation, reference export, lower-bound check, task lists, release verification, test runner |
| `tests/` | test modules (`python scripts/run_tests.py`) |
| `docs/` | documentation |
| `CHECKSUMS.sha256` | SHA-256 of every data file outside the instance folders |

## Documentation

- [FORMAT.md](docs/FORMAT.md): instance and plan files, with annotated examples; validator
- [REFERENCE.md](docs/REFERENCE.md): reference solutions, certificates and their columns
- [RESULTS.md](docs/RESULTS.md): run files, run conditions and row fields
- [USAGE_POLICY.md](docs/USAGE_POLICY.md): usage rules and reporting checklist
- [DATA_CARD.md](docs/DATA_CARD.md): generation, composition and limitations
- [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): rebuilding the instances, runs, statistics and reference solutions
- [CHANGELOG.md](CHANGELOG.md): versions and updates of the reference solutions

## Citation

Please cite the accompanying article and the repository with its version tag and commit; see
[CITATION.cff](CITATION.cff).

## License

Code: MIT ([LICENSE](LICENSE)). Data (`instances/`, `reference/`, `results/`, `examples/`): CC BY 4.0
([LICENSE-DATA](LICENSE-DATA)).

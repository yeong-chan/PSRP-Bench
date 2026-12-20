# Data card

## Summary

PSRP-Bench is a set of 9,900 instances of the planar storage retrieval problem in shipyard stockyards: a target block
must be brought to the exit side of a rectangular yard by relocating and temporarily retrieving the blocks that hem
it in, with the fewest moves and then the shortest total travel distance. The release contains the instances, a
reference solution for every instance and payload level, every run behind those solutions, the solvers and an
independent plan validator.

| | Development set | Test set |
|---|---|---|
| Instances | 900 (100 per domain) | 9,000 (1,000 per domain) |
| Use | choosing methods and settings | reporting, evaluated once per method |
| Domains | grids 10X10, 15X10, 20X10 x occupancy rates 0.3, 0.5, 0.7 | same |
| Payload levels with reference solutions | `inf`, `600`, `400` | `inf`, `400` (all instances), `600` (instances 1-300 of each domain) |
| Run results | outcomes, plans, effort counts, lower bounds | the same, with times and placement |

## Generation

Each instance is drawn by `psrp.problem_generator` with the rules below and then certified (`psrp.feasibility`).

| Item | Rule |
|---|---|
| Occupied-cell budget | `floor(YOR * W * H)` cells including the target; placement stops when fewer than 2 cells remain |
| Footprints (target and obstacles) | 1x2, 2x1, 2x2, 3x1, 1x3, 3x2, 2x3, 3x3 (columns x rows) |
| Obstacle footprint | uniform among the footprints that fit the remaining budget |
| Obstacle position | uniform; an overlapping draw is repeated, and a candidate is abandoned after 500 consecutive overlaps |
| Target | footprint uniform among the 8; left column uniform in `0 .. floor(W/2)`; row uniform; weight 1 t |
| Obstacle weight | area x U(50, 100) t, hence 100-900 t |
| Trivial exclusion | a candidate is discarded if the target alone can reach the exit column through free cells |
| Acceptance | certified feasible at 400 t with TR available and transporter access enforced: obstacles are peeled off by TR from the exit side, and if that does not free the target, a breadth-first search over states decides, with a cap of 30,000 expanded states; infeasible and undecided candidates are discarded |
| Seeds | one per set and grid (dev 1001, 1002, 1003; test 2001, 2002, 2003 for 10X10, 15X10, 20X10); the rates 0.3, 0.5, 0.7 are drawn in that order from the same stream |
| Duplicates | no two instances share a layout |

Feasibility is monotone in the payload level, so every instance is feasible at 600 t and at the unrestricted level
too. A set is reproducible as a whole from its seeds; a single instance is not, because the admission decisions
determine how many candidates precede it. The instance files, identified by their domain digests, are therefore the
primary data.

Candidates and verdicts:

| Set | Candidates | Trivial | Infeasible | Undecided | Accepted (peeling / search) |
|---|---:|---:|---:|---:|---:|
| dev | 1,308 | 268 | 136 | 4 | 900 (862 / 38) |
| test | 13,702 | 3,165 | 1,506 | 31 | 9,000 (8,657 / 343) |

Per-domain verdicts are in `instances/_gen_stats/`; `instances/_gen_stats/label_cache_cap30000.jsonl` holds the
certification verdicts of the candidates and makes regeneration faster without changing the result.

## Composition of the test set

Instances have 4 to 54 blocks (mean 21.4). 94.9% contain at least one block heavier than 400 t, which is unmovable at
the restricted level; blocks heavier than 600 t are 3x3 blocks only. The target is accessible in the initial state in
96.7% of the instances of 10X10 at rate 0.3 and in 0.6% of those of 20X10 at rate 0.7.

Difficulty strata (A* expansions at the unrestricted level, see [REFERENCE.md](REFERENCE.md)):

| S1 (<= 5) | S2 (6-50) | S3 (51-500) | S4 (> 500) | open at 300 s |
|---:|---:|---:|---:|---:|
| 3,034 | 1,821 | 1,324 | 1,582 | 1,239 |

Certificates of the reference solutions:

| Level | Instances | Optimal | Open | Open with a plan (move-certified) | Open without a plan |
|---|---:|---:|---:|---:|---:|
| `inf` | 9,000 | 8,210 | 790 | 756 (329) | 34 |
| `600` | 2,700 | 2,443 | 257 | 244 (60) | 13 |
| `400` | 9,000 | 7,837 | 1,163 | 425 (209) | 738 |

## Development set

The development set was generated, certified and solved with the same code and the same limits per task. Its runs
were made with many tasks at a time on both processors, so their times are not comparable with those of the test set
and are not released; outcomes, plans, effort counts and lower bounds are unaffected. All three levels cover all 900
instances.

| S1 (<= 5) | S2 (6-50) | S3 (51-500) | S4 (> 500) | open at 300 s |
|---:|---:|---:|---:|---:|
| 279 | 198 | 145 | 160 | 118 |

| Level | Instances | Optimal | Open | Open with a plan (move-certified) | Open without a plan |
|---|---:|---:|---:|---:|---:|
| `inf` | 900 | 829 | 71 | 65 (24) | 6 |
| `600` | 900 | 819 | 81 | 73 (14) | 8 |
| `400` | 900 | 786 | 114 | 88 (19) | 26 |

## Limitations

- **Synthetic instances.** Footprints and positions are drawn uniformly, with a single target in a static yard; no
  instance comes from yard records, and arrivals, departures and due dates are outside the model. Transfer to a
  particular yard should be checked on its own layouts.
- **Selection.** Only candidates certified feasible at 400 t within 30,000 expanded states are kept, and the
  certification checks transporter access from the exit side, which is sufficient but not necessary under the access
  rule of the benchmark. Candidates that reached the cap or were rejected by the bounded search may be feasible and
  are likely to be among the hardest, so the set is limited by the certification.
- **Openness depends on the machine.** Whether an instance is open depends on the released implementation and the
  24 GiB memory cap of the reference runs. More memory or a better method may close it; the recorded pair
  (`lb`, `lb_expansions`) keeps every bound checkable.
- **Gaps of open instances.** For an open instance the released plan may be far from optimal (`plan_J / lb - 1`
  reaches 2.62 at the unrestricted level and 3.42 at 400 t), and the bound comes from one family of search methods.
- **Times.** The measurement cores were isolated, but the other processor of the server was used by other users
  during parts of the test-set runs. Wall-clock times are a reference under the stated conditions; compare effort
  counts across machines.
- **Scope.** Rectangular yards with one exit side, rectangular blocks of eight footprints, and one target per
  instance. The solvers also handle other yards and block shapes; `examples/general_yards/` holds 120 such instances
  (an L-shaped yard with two exits, polyomino blocks) with A* runs, generated by `scripts/generate_general_yards.py`,
  but they are not part of the benchmark.

## License

The data (`instances/`, `reference/`, `results/`) are released under CC BY 4.0 ([LICENSE-DATA](../LICENSE-DATA)),
the code under the MIT license ([LICENSE](../LICENSE)).

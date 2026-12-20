# Usage rules and reporting checklist

Results on PSRP-Bench are comparable only if they are obtained and reported in the same way. We ask users to follow
seven rules.

1. **Development before test.** Methods and settings are chosen on the development set. The test set is evaluated
   once per method and per version of the problem definition, on all 9,000 instances; if a subset is unavoidable,
   it is instances 1 to n of every domain, with n stated. The test set is not used for training or tuning
   (`instances/test/LOCKED.json`).
2. **What to report.** The solve rate as a function of the time limit and of the expansion budget; `J` with `K` and
   `D`; the comparison with the optimal cost where it is known; expansions, generated nodes, heuristic evaluations
   and peak memory; and, for open instances, the gap to the released lower bound and the kind of certificate.
3. **Strata.** Results are reported per difficulty stratum (`stratum` in `reference/<set>/reference_solutions.csv`)
   as well as in aggregate, which the easy instances dominate.
4. **Conditions.** Hardware, number of concurrent tasks, memory cap and core assignment are reported. Wall-clock time
   is a reference value and is not compared across machines.
5. **Repetitions.** Deterministic methods repeat the timing three times and report the coefficient of variation;
   stochastic methods report the number of repetitions and the distribution of outcomes.
6. **Plans.** A reported plan passes the validator (`python -m psrp.validate`) and states the access rule and the
   payload level. It is called optimal only if its cost equals the released lower bound. An improvement on an open
   instance (a cheaper plan or a higher lower bound) is submitted as an issue with the plan file or the bound and the
   method that produced it; it is validated, recorded in [CHANGELOG.md](../CHANGELOG.md) and released as a minor
   version. The instances never change.
7. **Names and citation.** Regenerated or modified instance sets are published under a different name. The benchmark
   is cited with the repository address, version tag and commit (see [CITATION.cff](../CITATION.cff)). Results of
   MBP-R are results of our adaptation of the minimal blocking path method to rectangular blocks, not of that method
   itself.

## Checklist

Copy this list into the supplementary material of a paper that reports results on PSRP-Bench.

- [ ] Methods and settings were fixed on the development set before the test set was run.
- [ ] Set, version tag and commit of PSRP-Bench; payload levels; access rule `last`; TR available.
- [ ] Instances evaluated: all 9,000, or instances 1 to n of every domain with n stated.
- [ ] Solve rate by time limit and by expansion budget, per domain and per stratum, with the aggregate.
- [ ] `J`, `K` and `D`; comparison with `J_opt` where known; for open instances, the gap to `lb` and the certificate.
- [ ] Expansions, generated nodes, heuristic evaluations and peak memory, per stratum.
- [ ] Hardware, operating system, language and version, concurrent tasks, memory cap, core assignment.
- [ ] Timing repeated three times with the coefficient of variation, or, for stochastic methods, the number of
      repetitions and the distribution of outcomes.
- [ ] All plans passed `python -m psrp.validate`; plans are released in `psrp-plan/1` format.
- [ ] (Recommended) Statistical comparisons are paired by instance (solve rates: McNemar; costs and effort: Wilcoxon on commonly
      solved instances), with a correction for multiple comparisons.

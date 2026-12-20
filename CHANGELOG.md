# Changelog

Versions follow `MAJOR.MINOR.PATCH`. The instances never change within a major version; a minor version records
improvements of the reference solutions (a cheaper plan or a higher lower bound for an open instance), a patch
version changes code or documentation only.

## 1.0.0

First release.

- Instances: development set (900) and test set (9,000), revision 2 of the generator settings
  (`instances/manifest.json`).
- Reference solutions for every instance and payload level of both sets, with the plans and the runs behind them.
- General-yard examples outside the benchmark (`examples/general_yards/`, 120 instances) with A* runs.
- Code: generator and certification, A*, WA*, GBFS, MBP-R, experiment runner, analysis, plan validator.

## Updates of the reference solutions

Each accepted improvement is listed with the instance, level, previous and new values, method and version.

| Version | Set | Instance | Level | Previous | New | Method |
|---|---|---|---|---|---|---|

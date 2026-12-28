# When a version is stable: design

Status: approved on 2026-12-28, in work. The limits, the measurements and the procedure are in the
[Handbook](../../handbook/stable.md). This file says how they come about.

## Why

Until now 1.0.0 was to follow "some weeks without a serious problem" after a candidate. That
proves little and has no result that could be passed or missed. Measurements that anybody can
repeat take its place.

**Goal:** a list of limits and a procedure that say yes or no about one commit.

**Not a goal:** better structures, new functions, or a promise that no error is left.

## Approaches

| Approach | What it gives | Why not, or why |
| --- | --- | --- |
| Wait some weeks after a candidate | Reports of users, if there are any | No limit that can be passed or missed |
| Rely on the present checks | Fast, all exist | They say nothing about most nets, about differences between computers, about speed, or about errors that no test looks for |
| **Limits fixed before the measurement, all on one commit** | Yes or no, and numbers to publish | Chosen |

## What was known at the start

For commit `f8341fc2`, on 2026-12-28:

| Limit | Known |
| ---: | --- |
| 1 | Not measured in this way |
| 2 | Finite blocks: 71 % of 229 MOFs that were new, 73 % of 300 of the development |
| 3 | At most 1.0 % |
| 4 | 55 random nets with blocks that fit: all built. Rods and sheets: every week, those that suit their index |
| 5 | The tests pass on all systems. Results were never compared with each other |
| 6 | 21 of 22 jobs, and the last one by hand, because GitHub had no macOS computer. Coverage 98 %. No errors on purpose |
| 7 | The record of the interface has no loss. The old code never ran as a whole |
| 8 | No record |
| 9 | The wheel works on Linux |
| 10 | Not tried |

## Work packages

Each has its own branch and pull request and is reviewed by another family of models than the one that wrote
it. They can be written side by side. The measurements run one after the other, since they need
the whole computer.

| | Content | Programs | Limits |
| --- | --- | --- | --- |
| Base | Limits, record, `make stable`, gate in `make release-check` | `limits.py`, `record.py`, `release.py` | |
| A | Samples, independent comparison, shares | `crystals.py` | 1, 2 |
| B | Builds with every net, block, rod and sheet | `builds.py` | 4 |
| C | One set of builds on all systems, known materials, time and memory | `systems.py`, `materials.py` | 3, 5, 8 |
| D | Jobs, coverage, errors on purpose | `checks.py` | 6 |
| E | Code of 0.2.3, installation from PyPI | `old_code.py`, `installation.py` | 7, 9 |
| F | Rounds of testers, after A to E are met | `testers.py` | 10 |

## Not part of it

Whether RCSR agrees with the distribution of its nets. Version 0.2.3 on PyPI has them already, so
1.0.0 changes nothing. The question stays open beside this procedure.

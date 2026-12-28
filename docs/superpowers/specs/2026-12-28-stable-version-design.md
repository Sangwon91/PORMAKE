# When a version is stable

Status: proposed on 2026-12-28, not approved yet.

## Why

The Handbook says that 1.0.0 follows "some weeks without a serious problem" after a candidate.
That proves little: few people install a candidate, nobody has to report a problem, and silence
looks the same as success. This design replaces the waiting time with measurements that anybody
can repeat. A version is stable when it passes all of them, and for no other reason.

**Goal:** a list of limits and a procedure that say yes or no about one commit.

**Not a goal:** better structures, new functions, or a promise that no error is left.

## Approaches

| Approach | What it gives | Why not, or why |
| --- | --- | --- |
| Wait some weeks after a candidate | Reports of users, if there are any | No limit that can be passed or failed |
| Rely on the present checks | Fast, all exist | They say nothing about most nets, other computers, speed, or errors that no test looks for |
| **Limits fixed before the measurement, all on one commit** | Yes or no, and numbers to publish | Chosen |

## A serious defect

One of these. Anything else is a normal issue and does not stop a release:

1. A wrong composition, bond or connection without a warning.
2. An internal error instead of a structure or a refusal that says what to change.
3. A documented step that does not do what the text says.
4. A script for 0.2.3 that breaks, unless the changelog names the change.

## Limits

"Now" is what is known on 2026-12-28 about `f8341fc2`.

| | Limit | Now |
| --- | --- | --- |
| 1 | **Unknown crystals, errors.** 1,000 MOFs and 200 COFs that no measurement has used: no serious defect | None in 229 MOFs with finite blocks (2026-12-27). Not measured in this way |
| 2 | **Unknown crystals, accuracy.** The share built within 0.5 Å is at most 5 points below that of the crystals used in the development, measured by the same program | 71 % and 73 %, finite blocks only |
| 3 | **Known materials.** All cell lengths of the ten materials in the Handbook within 1.5 % | At most 1.0 % |
| 4 | **Everything in the package.** Each of the 2,404 nets, 903 blocks, 1,695 rods and 406 sheets is in at least one build. No serious defect, and each build ends within 10 minutes and 4 GB | Rods and sheets: every week, those with a known net. Nets: a few dozen in the tests, and 55 of 55 in a trial |
| 5 | **The same everywhere.** 100 builds and the 35 test crystals give the same atoms and bonds, and cell lengths within 0.001 Å, on Linux, Windows and macOS, with Python 3.12 and 3.14, and the oldest and newest dependencies | The tests pass on these systems. The results were never compared with each other |
| 6 | **Tests that notice errors.** All 22 jobs pass on the commit; one that did not run counts as failed. Coverage is at least 95 %. Of 200 errors put into the code on purpose, the tests find at least 90 % | 21 jobs passed or were repeated by hand, coverage 98 %, errors on purpose never tried |
| 7 | **Old scripts.** All code in the README, scripts and notebooks of 0.2.3 runs, unless the changelog names the change. The record of the interface has no loss | The record has no loss. The old code was not run as a whole |
| 8 | **Speed.** The ten known materials take at most 1.5 times the recorded time and memory on the same computer | Not recorded |
| 9 | **Installation.** The package from PyPI works on the three systems with three versions of Python, away from the sources | The wheel does, on Linux |
| 10 | **Nothing left to find.** Testers who know only the public documents solve 60 tasks per round. Two rounds in succession end without a serious defect | Not tried |

### How they are measured

- **1 and 2.** Draw from the 2,221 compounds of CoRE MOF 2019 and the 784 CURATED COFs that are in no
  sample, no list of the development and no record of a measurement. Programs counted refusals by
  kind over the whole sets before; the report says so. Names go to `tests/data/samples/` before the
  first run. Composition, bonds and connections are compared by a program that does not use
  PORMAKE, but pymatgen, spglib and networkx. A refusal with a reason is no defect; its share is
  reported. With no defect in 1,200, the true share is below 0.25 % (95 %).
- **4.** For every node type, take the bundled block with the right number of connection points
  that fits best among a few. Compare the bonds with the edges of the net, read the CIF file back,
  and look for numbers that are not finite. Nets for which no block exists get an artificial one.
- **6.** The errors are changes of one operator, constant or condition at random places of
  `src/pormake`, chosen with a fixed seed. An error that changes no result does not count; a
  reviewer who did not choose it confirms this.
- **10.** Each round has two testers, who start new, see only the public documents and the installed
  package, and solve 30 tasks each, five for each of the six questions of
  [purpose.md](../../handbook/purpose.md#why-each-part-exists). Tasks do not repeat between rounds.
  The author of the code judges no finding; a script that shows it does.

## Procedure

1. **Fix the limits.** This list goes into the Handbook and the programs into the repository before
   anything is measured. Try the programs on crystals of the development only. After the first
   real measurement no limit changes for this version.
2. **Freeze.** From then on `main` takes only corrections of what failed. Everything else waits for
   1.1.0.
3. **Measure** all of 1 to 8 on one clean commit, then 10.
4. **If something fails,** write a test that fails, correct it, and measure all again on the new
   commit. If the correction came from an unknown crystal, draw a new sample. There are enough for
   two. If the second one fails as well, or if the fifth round of testers still finds a serious
   defect, the version is not stable: stop and say so.
5. **Record.** The programs write `docs/releases/1.0.0.md` with commit, commands and values.
   `make release-check` refuses a full version without this file, with a limit that was not met, or
   if `src/pormake` differs from what was measured in more than the version.
6. **Publish.** `1.0.0rc1` goes to PyPI to test 9, because a file there can never be replaced.
   A project that depends on PORMAKE runs its own tests with it. If both pass, the same code becomes
   `1.0.0` on the same day. Every tag needs the word of the maintainer.

Later versions use the same list: 1.0.x needs 3 to 9, and 1.x all of them.

## Work packages

Each has its own branch and pull request, is written by one agent and reviewed by another family of
models. A to E can run side by side. Measurements run one after the other, since they need the whole computer.

| | Content | Limits |
| --- | --- | --- |
| A | Sample, independent comparison, report of the shares | 1, 2, 3 |
| B | Builds with every net, block, rod and sheet | 4 |
| C | One set of builds on all systems, compared; time and memory | 5, 8 |
| D | Errors on purpose | 6 |
| E | Code of 0.2.3, installation from PyPI | 7, 9 |
| F | `make stable`, the report and the gate in `make release-check` | Procedure 5 |
| G | Rounds of testers, after A to F are met | 10 |

## Not part of it

- Whether RCSR agrees with the distribution of its nets. Version 0.2.3 on PyPI has them already, so
  1.0.0 changes nothing. The question stays open beside this procedure.
- Known limits in [purpose.md](../../handbook/purpose.md#known-limits). They are documented and are no
  defects.

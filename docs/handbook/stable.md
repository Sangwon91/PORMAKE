# When a version is stable

> **At a glance**
>
> A release needs measured evidence that people can build and check structures,
> run their old scripts and install the package. The [procedure](#the-procedure)
> says which limits apply to each version.

## A serious defect

1. The composition, a bond or a connection is wrong, and no warning says so.
2. An internal error ends the work, instead of a structure or a refusal that says what to change.
3. A step in the documentation does not do what the text says.
4. A script for an earlier version breaks, and [CHANGELOG.md](../../CHANGELOG.md) does not name the change.

A refusal with a reason and a [known limit](purpose.md#known-limits) are acceptable.
For an argument of the wrong type, Python's `TypeError` can explain the refusal.
An `AttributeError` cannot. A crystal worker that dies, exceeds 600 seconds or
uses more than 4 GB counts as a serious defect. Errors in the checker count too.

## The limits

[The program](../../.github/scripts/stable/limits.py) sets the limits.
`tests/test_stable.py` checks the numbers in this table.

| | What we check | What passes |
| ---: | --- | --- |
| 1 | New crystals | At least 700 crystals, including at least 150 three-dimensional frameworks. At most 1 % have a serious defect |
| 2 | Known crystals | At least 5447 crystals. At most 0.5 % have a serious defect. No group loses more than 1 percentage point in accuracy |
| 3 | Cell lengths | For the [10 reference materials](verification.md#check-a-build-by-hand), every length is within 1.5 % of the measured value |
| 4 | Bundled data | Try all 2404 nets, 903 building blocks, 1694 rods and 405 sheets. Build at least 95 % of the nets and 95 % of the blocks. No serious defect, no build over 10 minutes or 4 GB |
| 5 | Reproducibility | Compare 100 builds and 35 test crystals across 5 environments on 3 operating systems. Identical atoms and bonds, cell vectors within 0.001 Å |
| 6 | Automated tests | At least 22 GitHub jobs pass, none fail or go missing, and tests reach at least 95 % of Python lines |
| 7 | Old scripts | All 38 examples, scripts and notebooks from 0.2.3 run unless the changelog explains the break. No loss from the public interface |
| 8 | Speed and memory | For the 10 reference materials, at most 1.5 times the recorded CPU time and peak memory. Even the slowest median build takes at most 10 CPU seconds |
| 9 | Installation | All 9 installations from PyPI work across 3 operating systems and 3 Python versions |
| 10 | Tasks chosen by testers | The last round has at least 60 tasks and at most 3 serious findings. No serious finding remains uncorrected |

## How the criteria changed

### The sixth sample

The owner relaxed the criteria **after** the [sixth assessment](../../tests/data/samples/README.md#sixth-assessment-results)
failed on `286062c7`. It still fails its own limits. Six new MOFs had serious
defects, four due to the checker. The adjusted loss of accuracy was 7.53
percentage points against a limit of five. Its crystals now serve only as
known examples. The next assessment uses a new commit and a new draw.

Even at one defect per 950 MOFs, the chance of seeing zero in 950 was
only 37 %. Each failure used up another 950. The old accuracy comparison
also depended on the mix of structures. Layers made up 38 % of the sixth
MOF sample and 0.3 % of development. Two clean tester rounds had to start
again after every correction. [Decision 0019](../adr/0019-realistic-criteria.md)
explains the new tolerances and their limits.

### The seventh sample

The [seventh assessment](../../tests/data/samples/README.md#seventh-assessment-results)
is the first with these limits. It passed on `f6a1d920` with 6 serious
defects among 757 new crystals.

## How they are measured

### Crystals (1 and 2)

The [independent checks](verification.md#independent-checks-on-crystal-structures)
use pymatgen, spglib and networkx to compare composition, bonds and
connections. Every file counts, including refusals. Count a crystal with
several serious defects once. If the file leaves a choice of sites and the
refusal recommends it, try again with `ambiguous="accept"`.

**New crystals.** The [seventh sample](../../tests/data/samples/README.md#the-seventh-sample)
contains 757 ordered MOFs from 757 papers, with 594 layers and 163
three-dimensional frameworks. It favors clear organic bridges, has few
three-dimensional frameworks and contains no COFs. Verify the manifest
and the independent classification by dimension against their registered
SHA-256 digests. All 757 must be measured. Seven affected crystals pass,
eight fail. Report counts for both dimensions and the exact one-sided
95 % binomial upper bound. The limit applies to the observed rate.

**Known crystals.** Repeat the [same files](../../tests/data/samples/README.md#known-crystals-for-regression-checks)
to detect regressions. This says nothing about unseen crystals. A crystal
counts as accurate if one of the [three builds](verification.md#how-many-crystals-come-out-right)
places every non-hydrogen atom within 0.5 Å in every framework. Compare
cells over the same number of formula units, allowing up to 12 % stretch
or compression in any direction.

Subtract today's share from the first measured share in each group.
Use the largest loss, which is negative if all three groups improved.
The original shares were 2525/3800 for MOFs of samples three through six,
340/647 for their COFs and 735/1000 for development MOFs.

```bash
make stable ARGS="crystals --sample known --data ~/paper-records/inputs/data --retired ~/paper-records/stable --out FOLDER"
```

Add `--limit 20` for a trial. The default is two workers. Use `--processes 8`
on a machine with enough memory. Repeat the same command to resume.

### Materials, builds and systems (3, 4, 5 and 8)

Compare conventional cells, with hexagonal axes for ZIF-7 and quartz.
If equal lengths differ by more than 0.001 Å or an angle is off by more
than 0.01°, count at least 100 % error. For each material take the medians
of seven fresh processes for import time, build time and peak resident
memory. Compare each with `speed.json` on the same processor model.
Only build CPU time enters the ten-second limit.

For every net choose the closest fit among up to five blocks of the
right coordination, using zinc with the required connections if none
exists. Try remaining blocks on suitable nets, linkers on edges and caps
at missing linkers. Try all [indexed pairs](data-sources.md#what-can-be-built)
for rods and sheets. Check each connection point, bond, length and periodic
image against the blocks and net. Read the CIF back. Repeat a timed-out
parallel build alone and use that time.

Compare every pair of systems, including the oldest and newest supported
libraries. Preserve atom indices and periodic bond images when wrapping.
Align *a* along *x* and *b* in the *xy* plane so angle changes count too.
Count each failed or missing structure once.

### Tests and compatibility (6 and 7)

Use `make stable ARGS="checks --coverage-only --out FOLDER"` for the
GitHub jobs and line coverage. A skipped job has not passed. Before a
major release or after large test changes, also try deliberate errors
with `make ci-checks BRANCH=main`. The [last draw](https://github.com/Sangwon91/PORMAKE/actions/runs/52852960202)
on `286062c7` found 166 of 200 (83 %). None of the misses changed a
comparison structure. These two shares are notes and do not decide release.

The optional check draws Python changes with a fixed seed and limits each
kind to a quarter. An independent reader explains equivalent changes in
`survivors.json`. Try misses on 210 separate structures with
`make stable ARGS="checks --try FILE --crystals DATA --out FOLDER"`.
Use `--reviewed FILE` for replacements and a new `--draw` after adding tests.

With tag `v0.2.3` available, run the 33 README examples in order and count
each script and notebook once. Compare printed numbers, slots, CIF files,
public names and arguments. Each exception needs a changelog entry.

### Installation and testers (9 and 10)

The Stable installation workflow checks both pip and uv on each system
and Python version. Match the wheel files to the candidate commit, run
the first example, build from the command line and serve the local page.

Two testers follow [their brief](../../.github/scripts/stable/testers.md).
An independent [reader](../../.github/scripts/stable/readers.md) judges the
checks and findings. Count five distinct tasks per tester for each of the
[six questions](purpose.md#why-each-part-exists). Replace rejected tasks.
One round suffices, even from an earlier commit. Every accepted task must
pass again with the present wheel. The scripts of findings run again too.

A serious finding is corrected if its script failed with the original
package and passes now, or the reader explains the correction in `solved`.
Resolve serious findings from every round. A fourth serious finding in
the last round requires another round even after correction.

## The procedure

| Version | Limits required |
| --- | --- |
| Major release such as 1.0.0 or 2.0.0 | All |
| Candidate such as 1.0.0rc1 | All except 9 |
| Minor release such as 1.1.0 | All except 1 |
| Patch release such as 1.0.1 | 3 through 9 |

1. Freeze a commit. Run the required programs in `.github/scripts/stable/`
   with a common output folder, for example `make stable ARGS="builds --out FOLDER"`.
2. Only after 3 through 8 pass on that commit may the custodian run
   `make stable ARGS="crystals --sample seventh --sealed PRIVATE --final --out FOLDER"`.
   Open once. Resume only with the same journal, commit and environment.
   If 1 fails, add the draw to the known crystals. Another attempt at 1.0.0
   needs a new sample.
3. Record the results with `make stable-report VERSION=1.0.0 OUT=FOLDER`.
   `make release-check TAG=v1.0.0` rejects missing or failed measurements
   and measurements made with different package files.
4. Follow the [release procedure](operations.md#release-a-version). Measure
   installation on the published candidate. Only the same package files
   can become the final version.

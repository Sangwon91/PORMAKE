# When a version is stable

> **At a glance**
>
> A version is stable when one commit reaches the ten limits below, and for no other reason. The
> limits are fixed before anything is measured. Nobody waits for reports of users: few people try a
> candidate, nobody has to report a problem, and silence looks the same as success.

## A serious defect

One of these four. Anything else is an ordinary issue and does not stop a release.

1. The composition, a bond or a connection is wrong, and no warning says so.
2. An internal error ends the work, instead of a structure or a refusal that says what to change.
3. A step in the documentation does not do what the text says.
4. A script for an earlier version breaks, and [CHANGELOG.md](../../CHANGELOG.md) does not name the change.

A refusal with a reason is no defect, and neither is a [known limit](purpose.md#known-limits). For an
argument of the wrong type, the `TypeError` of Python itself is a refusal: `'float' object is not
iterable` names the type. An `AttributeError` is not. `tests/test_wrong_objects.py` gives every public
function a name, a number, `None` and empty containers in place of each argument.

## The limits

`.github/scripts/stable/limits.py` holds the numbers that the programs use, and
`tests/test_stable.py` compares them with this table.

| | What | Limit | Why this number |
| ---: | --- | --- | --- |
| 1 | Unknown crystals: errors | Zero serious defects in 950 unseen MOFs and 250 unseen COFs, with [separate COF counts fixed for samples five and six](#after-the-fourth-sample) | With no defects in 1,200 independent draws, the one-sided 95% upper bound is below 0.25%. Report the actual denominators for each sample |
| 2 | Unknown crystals: accuracy | The share that is built within 0.5 Å is at most 5 points below that of the MOFs of the development. 950 unknown ones and 1000 of the development are measured by the same program | The difference has an error of about 2 points by chance alone. A larger one means that the rules suit only the crystals they were made with |
| 3 | Known materials | The cell lengths of the 10 materials that are [checked by hand](verification.md#check-a-build-by-hand) are off by at most 1.5 % | Quartz is the worst with 1.0 % |
| 4 | Everything in the package | All 2404 nets, 903 building blocks, 1694 rods and 405 sheets are tried at least once, without a serious defect. At least 95 % of the nets and of the building blocks can be built. No build takes more than 10 minutes or 4 GB | Users choose any of them. A laptop has 8 GB |
| 5 | The same everywhere | 100 builds and the 35 test crystals come out with the same atoms and bonds, and with cell lengths within 0.001 Å, in 5 environments on 3 operating systems, with the oldest and the newest libraries | One paper, two computers. Files are written with more digits than that |
| 6 | Tests that notice errors | All 22 jobs on GitHub pass; one that did not run has not passed. The tests reach 95 % of the lines, and find 80 % of 200 errors that were put into the code on purpose. At most 2 % of the 200 are missed and change one of 210 structures that no test uses | Lines that are reached are not yet checked. Only errors on purpose show that. In six trials the tests found 76 to 84 % of them. Few of the others change the result for a structure, and those few are counted by themselves |
| 7 | Old scripts | All 38 pieces of code in the README, the scripts and the notebooks of 0.2.3 run, unless the changelog names the change. The record of the interface has no loss | They are what users copied |
| 8 | Speed | The 10 known materials take at most 1.5 times the recorded time and memory on the same computer | Less is within the noise of a shared computer |
| 9 | Installation | The package from PyPI works in 9 clean environments: 3 operating systems with 3 versions of Python each | A file on PyPI can never be replaced |
| 10 | Nothing left to find | Testers who know only the public documents solve 60 tasks per round. 2 rounds in succession end without a serious defect | Tests find what their author thought of |

## How they are measured

Each limit has a program in `.github/scripts/stable/`, listed in `PROGRAMS` of `limits.py`:

```bash
make stable ARGS="builds --out FOLDER"
```

It writes the values and the commit into the folder, never a verdict: `make release-check` compares
the values with the limits whenever it is asked. A program refuses to measure a package with
changes that are in no commit.

- **Crystals (1 and 2).** The names of two samples, `third` and `fourth`, are in
  [`tests/data/samples`](../../tests/data/samples/README.md) since before the first run. Composition, bonds and connections are compared by code that uses pymatgen,
  spglib and networkx, and nothing of PORMAKE but its answers.
  A line beginning with `data_` inside a semicolon-delimited CIF text field
  stays part of that field. The reader checks the number of values in
  every loop before extracting coordinates. An incomplete row or an
  unterminated text field stops the comparison.
  A short metal–carbon distance can be a diagonal through a donor. Require
  an obtuse metal–donor–carbon angle and four nonmetal neighbors of carbon,
  or a closed metal–O–C–C–O ring with that angle at both oxygens and a
  second carbon neighbor on each carbon. Every bond in these paths must
  be short by the independent distance check and present in the correct
  cell image. Only then can the diagonal itself be absent. The separate
  test for two shared donors still applies.
  A third possibility is a carboxylate bridge between distinct metal
  images. The carbon has exactly three bonds with pairwise obtuse angles.
  It lies within 0.08 Å of the plane of its neighbors, one carbon at
  least 1.35 Å away and two oxygens at 1.15–1.32 Å. Each oxygen binds only
  that carbon and one metal. Both metal–O bonds must be short and at
  least 0.60 times the radius sum. Require the obtuse metal–O–C angle
  on the side of the missing diagonal. The [MOF-801 model](https://www.crystallography.net/cod/4121459.cif)
  provides the bridge for a test that moves one metal closer to carbon.
  The [deposited structure of FJ-19](https://doi.org/10.1021/ja906735v.s002)
  lists a fifth Ge–O contact of 2.320(10) Å. A contact of up to 2.34 Å
  (two standard uncertainties above that distance) can close a Ge–C–C–C–O
  ring if the four other bonds at Ge lead to one carbon and three oxygens.
  Require an O–Ge–O angle of at least 171.8° with one of those oxygens,
  two standard uncertainties below the reported 172.6(4)°.
  All four bonds and the rest of the ring must be short and present in
  the right images. Neither the input nor the output check requires this
  long contact or assigns it a bond order.
  A crystal counts as
  accurate if one of the three builds in [the comparison](verification.md#how-many-crystals-come-out-right)
  puts every atom except hydrogen within 0.5 Å in all its frameworks. The cells are
  compared over the same number of formula units, allowing up to 12 % stretch or
  compression in any direction. If the file leaves the choice of atoms open, a second
  attempt accepts the most likely arrangement.
  Each connected group of omitted sites needs evidence in the input. For
  oxygen, four nonmetal neighbors within 0.30 Å beyond the sum of the
  covalent radii indicate competing sites. Metal ions do not count.
  The oxygen and at least two of its neighbors must remain. This can
  explain a neighboring oxygen when neither site has two short O–H
  bonds. To account for a missing hydrogen, require a retained H and
  competing nonmetal neighbors other than H and O, one retained and
  one omitted. Crowding at oxygen cannot explain a missing carbon.
  A short O–O contact alone can be a real bond. If each oxygen also has
  two distinct hydrogens, the two waters cannot both be present. Require
  one whole water to stay and the other to be omitted with both of its
  hydrogens. This test uses the same 0.12 Å margin as the check for
  nonmetal bonds. Only the sites explained by these oxygen checks are
  accounted for. Any remaining omissions, including metals coordinated
  to the water, need independent evidence in each connected group.
  Every crystal stays in the denominator, including refusals. For each kind of MOF
  (finite blocks only, or rods or sheets), subtract the share of accurate builds
  among the unknown MOFs from that in the development sample. Average the differences
  in proportion to the numbers of unknown MOFs of each kind. A refusal before the
  kind is known counts as a miss against the higher development share. In the
  development sample, divide these misses between the kinds in proportion to their counts.
  Count a crash in that sample as a success for this comparison so it cannot lower
  the reference share. For CoRE MOF 2019, also report the difference using only
  files from `structure_11660` in both groups. In the [third and fourth
  samples](../../tests/data/samples/README.md#the-third-and-the-fourth-sample),
  all 950 unknown MOFs in each sample and all 1,000 development MOFs came from
  that folder. Restricting each comparison to this folder excluded no files
  and left both differences unchanged. These crystals can still have disordered sites.
  `--sample development` and `--sample COFs` rehearse all this with crystals that nobody has
  to keep closed.
- **Known materials and speed (3 and 8).** Compare conventional cells, with
  hexagonal axes for ZIF-7 and quartz. If equal lengths differ by more than
  0.001 Å or an angle is off by more than 0.01°, count at least 100 % error.
  Take the medians of seven runs in separate processes for import CPU time,
  build CPU time and peak resident memory of the whole process. Compare each
  with its record in `speed.json` on the same processor model.
- **Everything in the package (4).** Every net gets, on each type of node, the block with the right
  number of connection points that fits best among five or fewer. Where none has
  that number, a zinc atom with the connection points of the node takes its place.
  Each remaining node block gets the closest fit by RMSD among a few nets.
  Linkers go on edges and caps close the two ends of a missing linker.
  Rods and sheets get every pair of nets and linkers in
  [their index](data-sources.md#what-can-be-built). A missing linker name is
  filled in with E14. Without a net name, sheets are stacked and rods get
  `hcb` for three connection points, `hxl` for six and `sql` otherwise.
  Each connection point must be used once. The checks compare bonds and
  their lengths with the original blocks, and the bonds between blocks with
  the edges of the net. An exceptionally short or long bond between blocks
  needs a warning. The CIF file is read back to check the cell, atoms,
  bond types and which periodic images are joined.
  Several builds run at the same time. One that takes too long is tried again
  alone, and that time counts.
- **The same everywhere (5).** Compare every pair of systems, keeping atom
  indices and the periodic images of bonds when wrapping atoms into the cell.
  Compare cell vectors with *a* along *x* and *b* in the *xy* plane so a
  change of angle counts in Å as well. Even atoms of the same element count
  as exchanged if all sites match within 0.001 Å and their indices differ.
  Count a missing or failed structure once, even if several systems lost it.
  Start the comparison on the frozen branch with `make ci-systems BRANCH=main`.
- **Errors on purpose (6).** Each change is drawn with a fixed seed from the Python code of
  `src/pormake`. No kind of change accounts for more than a quarter of the sample. This check
  leaves out the JavaScript of the web page. Run `make stable ARGS="checks --out FOLDER"` again
  to finish an interrupted run. The tests first run on an unchanged copy in 24 parts.
  The saved `coverage.json` and its parts belong to that commit. For each change, the tests
  that reached the line run fastest first. Imports, cached results and shared test data can
  affect later tests too, so those tests follow. A failure, crash, hang or lost test counts
  as found. The worker writes each test name on its own line. Only a complete line
  starts the timer for that test. If the worker crashes halfway through a line, the
  report gives the last complete name. An unfinished line after a successful exit
  invalidates the measurement. A new skip alone does not count as found.
  A line of code never reached always counts as missed.
  Somebody who did not write the program reviews a copy of `survivors.json` and adds a
  `reviewer` name and a `reason` to each change that cannot affect the result.
  Then `make stable ARGS="checks --try FILE --crystals DATA --out FOLDER"` tries every
  missed error of that copy on 210 structures that no test uses: 120 MOFs and 30 COFs
  spread over the development lists, and 40 nets and 20 builds with rods or sheets from
  limit 4. `DATA` is the data folder of limit 1; repeat `--crystals` for separate folders.
  The program first builds each structure twice with the unchanged code. It leaves out
  those that take over 20 seconds or give two answers, and stops if they are more than a
  tenth. With the error in the code, it compares the
  [recorded numbers](verification.md#when-a-recorded-result-changes) and the words of
  refusals. A crash or a hang counts as a change.
  Run the checks again with `--reviewed FOLDER/survivors.json`. They replace the excused
  errors with fresh ones; review and try those that are missed again. An error that changed
  a structure cannot be excused. Both shares refer to the 200 errors after the review. An
  error that was not tried counts as one that changes a structure, and the result stays a
  trial until all have been tried.
  Tests that are written for a missed error prove nothing about the next one, so afterwards
  `--draw 2` takes 200 others, and so on. The notes say which draw it was.
  Start the first draw with `make ci-checks BRANCH=main` on the frozen branch.
  After adding tests for a miss, use `make ci-checks BRANCH=main DRAW=2` for
  the next assessment. Keep the same draw number when replacing changes
  that the independent reviewer proved equivalent.
  In **Stable checks** on GitHub, leave the seed empty for
  a measurement. Giving a seed makes it a trial. The workflow divides the changes among
  18 jobs by the time their tests took and waits for all 18 results. Download **outcome**
  for the numbers and the survivors. To repeat with a review, give the path of the
  reviewed file and the branch or commit that holds it. Keep the measured commit unchanged.
- **Old scripts (7).** With the tag `v0.2.3` available, `make stable ARGS="old_code --out FOLDER"`
  runs the 33 README blocks in order, then counts each script and notebook once. It compares
  printed numbers, slots, CIF files and the public names and arguments of both versions. Every
  allowed difference must still occur and have an explanation in the changelog.
- **Installation (9).** Start the Stable installation workflow on the candidate commit with its
  version on PyPI. Each system and Python version needs both pip and uv to install the package,
  reproduce the first example, build from the command line and serve the local page. Both copies
  of the installed files must match the files of the commit that go into the wheel. A missing
  report counts as a failure. A trial with a wheel writes `trial-9.json`.
- **Testers (10).** Two testers start each round without any knowledge but the public documents and
  the installed package, and check every answer without PORMAKE. Of each tester, five tasks count for
  each of the [six questions](purpose.md#why-each-part-exists). No task comes twice. `testers.md`, next
  to the programs, is all that they are told. A reader who wrote neither the code nor a report
  follows `readers.md`: it turns down tasks that check too little, and decides which findings are
  serious, with a reason that the report repeats. If tasks are then missing, the same tester writes
  others, and the reader reads these as well. The program runs every script again in a clean copy.
  A round with a serious defect never counts, and none counts as long as one is not solved. After any
  change of the package or the documents, two new rounds are needed.

## After the fourth sample

The [third and fourth samples](../../tests/data/samples/README.md#the-third-and-the-fourth-sample)
both failed limit 1. That assessment stopped at step 4. Use the earlier
files for diagnosis and regression checks only. Both original counts stand.

[Decision 0017](../adr/0017-fifth-sample.md) allowed one assessment of 1.0.0
with 950 MOFs and 89 COFs. The curators used every eligible COF they found
in a further search. The original target was 250 COFs. The decision kept
the zero-defect limit and the five-point accuracy limit.

On `422d9cf7`, limits 3–8 passed before the custodian opened the sample.
The [fifth sample](../../tests/data/samples/README.md#the-fifth-sample)
then failed both limits 1 and 2. Three unseen MOFs had serious defects.
The accuracy gap was 12.26 percentage points after adjustment for the
kinds of building blocks. Neither the tester rounds nor publication followed.

Keep all three measurements for diagnosis only. The crystal command refuses
the fifth sample even in a fresh folder. The release check rejects its
results even if someone supplies passing values. The original rules still
apply when reading the historical reports.

For any new plan, keep the paper data separate. Exclude compounds and
equivalent structures used in samples, development, tests and investigations,
even under other names. Independent curators record access, provenance,
selection, exclusions and counts. Compare size, chemistry, disorder and
solvent treatment with development. Fix the commitments before measuring.
The files stay with the curator.

Report raw and adjusted differences, counts, refusals, exclusions and
uncertainty by material class. For COFs also report results by evidence type
and the effect of grouping by paper. Keep the original journal, environment
and commit after an interruption. Earlier results cannot qualify a new commit.

## The sixth sample

[Decision 0018](../adr/0018-sixth-sample.md) covered one assessment of
1.0.0 with 950 MOFs and 58 COFs. The [curators](../../tests/data/samples/README.md#the-sixth-sample)
checked the new materials for earlier use. The development list still
contains 1,000 MOFs. These SHA-256 digests cover all three manifests.

| Manifest | SHA-256 |
| --- | --- |
| Unknown MOFs | `af2b5d85efe61a1fb72c77b8628222da90566a51d7e9309024612cbec8397776` |
| Unknown COFs | `76a3841b8596445c686eca20cc2f60d26d1b8874fa7b6d6cc7335525fbed6f91` |
| Development MOFs | `711cffba10cb6bfb0de0fa600a730b7bbf89f525b24982692514c9f8de2f46f2` |

The [first draw](https://github.com/Sangwon91/PORMAKE/actions/runs/52800255806)
on `d4a83eec` found 154 of 200 errors. Even if tests found all five
replacements for equivalent changes, the total could only reach 159.
Five missed errors changed results on the separate set of structures.
Both counts failed limit 6. The sample stayed closed.

On `286062c7`, [draw 2](https://github.com/Sangwon91/PORMAKE/actions/runs/52852960202)
found 166 of 200 errors. None of the misses changed a comparison structure.
Limits 3–8 passed. The custodian then measured all 2,008 structures once.
The [results by group](../../tests/data/samples/README.md#sixth-assessment-results)
include every refusal. Two limits failed.

- **Limit 1.** Six unknown MOFs had a serious defect. The independent CIF
  check raised four exceptions and flagged one missing C–K bond. One
  worker exceeded 600 seconds. No COF had a serious defect.
- **Limit 2.** The accuracy gap was 4.66 percentage points before adjustment
  and 7.53 points after adjustment for the kind of building block.
  The limit was five points after adjustment.

The sixth sample is retired. The crystal command refuses it even with a
fresh journal. The release check rejects its results for both a candidate
and a release. Reports keep the original denominators. Corrections and
diagnostic checks cannot change the decision. Another assessment requires
a new plan and independent structures.

## The procedure

1. **Freeze.** The programs are ready and were tried on crystals of the development only. From now on
   `main` takes only corrections of what fails here. Everything else waits for the next version.
2. **Measure** limits 3 to 8 on one commit, then 1 and 2 on a fresh sample, and then 10.
3. **If something fails,** stop the assessment. Reproduce the failure in a test before
   correcting it. A new commit needs its own measurements.
4. **Stop** when no independent sample remains or testers still find a serious defect in
   the fifth round. The version is not stable. Before another assessment, review a new plan.
   The [third through fifth samples](#after-the-fourth-sample) and the
   [sixth sample](#the-sixth-sample) are retired.
5. **Record.** `make stable-report` writes `docs/releases/` with every value, commit and command.
   This changes no file of the package, so what was measured stays valid.
6. **Publish** a candidate, `1.0.0rc1`, only to measure 9, and let a project that depends on
   PORMAKE run its tests with it. If both pass, the same code becomes `1.0.0` on the same day. See
   [how to release a version](operations.md#release-a-version).

`make release-check`, which runs before anything goes to PyPI, refuses a version if a limit was not
measured, was missed, or was measured with other files of the package than those in the tag. Keep each
assessment's rules fixed from the first measurement. The fifth and sixth sample decisions each govern one assessment.

| Version | Limits it needs |
| --- | --- |
| Candidate, such as 1.0.0rc1 | All but 9 |
| 1.0.0, 1.1.0, 2.0.0 | All |
| 1.0.1, with corrections only | 3 to 9 |

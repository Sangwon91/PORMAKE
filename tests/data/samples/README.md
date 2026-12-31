# Crystals that say how good PORMAKE is

The names of the crystals behind the tables in
[How many crystals come out right](../../../docs/handbook/verification.md#how-many-crystals-come-out-right).
Only the names are here. The files are in the published sets.

| File | Crystals | From |
| --- | --- | --- |
| `mofs-first.txt` | 300, drawn on 2026-12-24 | CoRE MOF 2019, all solvent removed, version 1.1.0 (12,020 files, 360 of them in the folder for disordered structures) |
| `cofs-first.txt` | 100, drawn on 2026-12-24 | CURATED COFs (984 files) |
| `mofs-second.txt` | 300, drawn on 2026-12-26 | The 11,420 of the same set that no sample had before |
| `cofs-second.txt` | 100, drawn on 2026-12-26 | The 784 of the same set that no sample had before |
| `mofs-third.txt`, `mofs-fourth.txt` | 950 each, drawn on 2026-12-28 | CoRE MOF 2019, see [below](#the-third-and-the-fourth-sample) |
| `cofs-third.txt`, `cofs-fourth.txt` | 250 each, drawn on 2026-12-28 | CURATED COFs, see [below](#the-third-and-the-fourth-sample) |
| `rods-test.txt` | 410 of the 805 with rods or sheets in any direction | CoRE MOF 2019, chosen by the hash of the file name |
| `mofs-development.txt` | 1,000 of the 2,500 crystals of CoRE MOF 2019 that served the development, one for each compound, drawn at random on 2026-12-28 | CoRE MOF 2019 |
| `cofs-development.txt` | The 284 that are in no sample. The measurement was rehearsed with them | CURATED COFs |

These numbers say how unknown crystals come out only as long as nobody changes PORMAKE because of
these crystals. So do not look for errors here, but in other crystals. If you change
something because of one of them all the same, add it to this table:

| Sample | Known before the first measurement | Changed after a look at a result |
| --- | --- | --- |
| First | 4 of the MOFs were in the half of the rods and sheets that served the development. 4 others have a name that begins like that of a crystal of the development | `BIBBUL`: symmetry that is hidden by the turns of the linkers (#115). `22351N2`: a start that was left out too early (#117) |
| Second | 15 of the MOFs were in the half of the rods and sheets that served the development, and 9 are in `rods-test.txt`. 5 others have a name that begins like that of a crystal of the development | Nothing |
| Third | Nothing | Measured on `9818ca0a`. Reports on 18 MOFs and 3 COFs led to corrections in [#221](https://github.com/Sangwon91/PORMAKE/pull/221). |
| Fourth | Nothing | Measured on `aca2c84b`. Reports on 15 MOFs prompted an investigation. `PUNSOH` led to preserving linker counts by type. `OJAZOP` led to checking the geometry of long Ge–O contacts. `PUWDAM` and `XANKOO` led to retaining supported oxygen donors when competing carbon sites screen them. The original `KUSQUM` model exposed a short C–N bond lost after a disorder choice. `NUYNAY` prompted a check for carboxylate bridges. |
| Fifth | No overlap found in the available records | Measured on `422d9cf7`. Three affected MOFs prompted investigation of carbon overlap, cobalt connectivity and memory use. Layers of rods prompted a separate check of reconstruction. |
| Rods | 10 were among the 300 MOFs that served the development of `decompose`. 28 have a name that begins like that of a crystal of the development | `YOMVIG`: an internal error where two rods have the same middle (#96) |

Programs read all crystals of both sets during the development, and what failed was counted by
kind. No other crystal of the samples than those in the table led to a change.

## The third and the fourth sample

Both samples failed [limit 1](../../../docs/handbook/stable.md#the-limits). Keep the original counts
even when the fault lies in the check. Both lists now serve diagnosis and regression checks. The 18 reports in
the fourth measurement concern 15 distinct crystals. Ten of those still met the distance target.

The MOFs were drawn from the
1,941 compounds of CoRE MOF 2019 that are in no other sample, in no list of the development and in
no record of a measurement, and that no note or program names. Files whose names begin with the same six letters are one
compound, and one of them was taken. For the COFs, 711 were left that no sample has and no note or
program names. `random.Random(20261228)` put both into an order, and the samples are the first and
the second part of it.

What is left differs from the whole collection. Crystals that were hard for PORMAKE were measured more often
during the development, so there are fewer of them here, and none from the folder for disordered structures.
The [lengths of metal bonds](../../../docs/handbook/data-sources.md#nodes-of-one-atom) and the bundled rods and
sheets come from the whole collection, these crystals included.

At most 41 of the original 1,941 MOFs and 211 of the 711 COFs remained after both draws.
All 984 COFs have since served in a sample or a rehearsal. Changing the seed cannot give
another independent set of 950 MOFs and 250 COFs.

## The fifth sample

**Retired on 31 December 2026.** The assessment on `422d9cf7` failed
[limits 1 and 2](../../../docs/handbook/stable.md#the-limits).
All 2,039 crystals counted. Keep these results even if a later change
corrects a defect in PORMAKE or in the checks.

| Group | Serious defects | Within 0.5 Å |
| --- | --- | --- |
| Unseen MOFs | 3/950 | 593/950 (62.42%) |
| COFs | 0/89 | 32/89 (35.96%) |
| Development MOFs | 0/1,000 | 735/1,000 (73.50%) |

Two MOFs showed an overlap between carbon atoms and a discrepancy in Co–Co
connectivity, respectively. The worker for a third MOF exceeded 4 GiB. The MOF
accuracy difference was 11.08 percentage points before adjustment and 12.26
afterwards (approximate 95% interval 8.22 to 16.23 points). In the connectivity
screen, 162 of 385 two-dimensional MOFs and 431 of 565 three-dimensional MOFs
met the distance target. Only three development MOFs were classified as
two-dimensional. This limits comparisons within that group.

Of the COFs, one of seven refinement models and 31 of 82 powder-supported
models met the distance target. Giving each paper equal weight gives 41.77%.
Omitting each paper in turn gives a range from 32.94% to 38.55%.
With zero defects among 89 COFs, the 95% Wilson interval is 0 to 4.14%
if structures are independent. Several came from the same paper.

[Decision 0017](../../../docs/adr/0017-fifth-sample.md) applied only to this
assessment of 1.0.0. The independent curators kept individual names and
coordinates private. The commitments in [limits.py](../../../.github/scripts/stable/limits.py)
identified the complete sample before the first measurement.

Each of `mofs.sha256` and `cofs.sha256` lists a SHA-256 digest in lower-case
hexadecimal, two spaces and the relative path `mofs/DIGEST.cif` or
`cofs/DIGEST.cif`. Sort by digest and end every line with LF. The same digest
names the file and covers its bytes. The development commitment uses the same
line format with the original base names from [the list](mofs-development.txt).
The three commitments cover the bytes of these lists. No individual crystal or
paper receives extra credit for appearing in more than one collection.

### MOFs

The curator selected 947 files from [DREAMS COD](https://zenodo.org/records/23540448)
and three from the [CoRE MOF 2025 supporting information](https://zenodo.org/records/15621349).
The experimental evidence came from the [Crystallography Open Database](https://www.crystallography.net/cod/)
for 949 files and an author supplement for one. The curator checked retained
sites against the original structures and accounted for removed guests and
solvents. Of the 950 files, 256 had terminal solvent removed, which can
change metal coordination.

The exclusion set included both CoRE 2019 collections, the entire earlier
CURATED COF collection, fixtures and previous investigations. The curator
linked related records by publication, accession, composition, cell and
periodic connectivity. Unresolved identity, disorder and unexplained changes
excluded a family.

An independent reviewer matched all 950 files to the original archive members
byte for byte and reconstructed the family and publication counts. The review
found no earlier use in the available records. Some older records lack a
publication link or a structural fingerprint. For example, 1,060 historical
MOFs lacked the additional fingerprint that omits terminal branches. Other
comparisons were available for these files. Undocumented aliases may remain.

Of 2,396 provisional families, 1,493 qualified. The draw took one structure
per family and publication DOI. It gave priority to matching the development
set in three-dimensional connectivity, then large three-dimensional structures,
then size and metal composition. A large structure has more than 200 non-hydrogen
sites per primitive cell. The curator then preferred fewer terminal solvent
removals and broke ties by the rank of the SHA-256 digest of the seed
`PORMAKE-fifth-d11cfa62`, LF and the file digest. Two draws agreed byte for byte.

The connectivity screen identified 565 of 950 as three-dimensional, compared
with 955 of 1,000 in development. Of these, 115 and 253 respectively were
large. The accuracy comparison adjusts for the kinds of building blocks.
Differences in connectivity, source and preparation can still affect it.

### COFs

The final search covered 44 unresolved tables from 20 papers. One table
lacked a clear cell assignment. The other 43 joined 76 earlier leads.
The curator checked original articles and supplements available through
[PubMed Central](https://pmc.ncbi.nlm.nih.gov/) and [Figshare](https://figshare.com/).
The review excluded nine matches to earlier data, nine uncertain identities
and twelve unresolved conflicts in the structures or source tables.
All 55 qualifying earlier leads and 34 new ones entered the sample.

The 89 structures represent synthesized products from 40 papers. Seven use
coordinates the authors attributed to diffraction refinement, including
constrained models. The other 82 use author models supported by powder
diffraction. The measurements therefore test the supplied models. They
cannot establish unique experimental atom positions for all 89 products.
The curator transcribed the reported cells and fractional positions without
optimizing them and used standard symmetry operations. One table supplied
only non-hydrogen sites. Access terms vary. The source tables, derived
files and individual identifiers stay outside this repository.

The sample includes 73 two-dimensional and 16 three-dimensional networks.
Seven contain metals. A paper contributes between one and eight structures.
Results within a paper may be correlated, and requiring complete, readable
tables favors ordered models. Report the two evidence groups separately
alongside the full count and check how much the results depend on papers
that contributed several structures.

## The sixth sample

[Decision 0018](../../../docs/adr/0018-sixth-sample.md) covered a single
assessment. Its three commitments used the same manifest format as the
fifth sample. The same 1,000 development MOFs provided the reference.

| Manifest | SHA-256 |
| --- | --- |
| Unknown MOFs | `af2b5d85efe61a1fb72c77b8628222da90566a51d7e9309024612cbec8397776` |
| Unknown COFs | `76a3841b8596445c686eca20cc2f60d26d1b8874fa7b6d6cc7335525fbed6f91` |
| Development MOFs | `711cffba10cb6bfb0de0fa600a730b7bbf89f525b24982692514c9f8de2f46f2` |

### Original MOF deposits

The search started with 533,486 entries in a [snapshot](https://huggingface.co/datasets/LMucko/crystallography-open-database/tree/7d0b1c92860e8092ac469c6d3780f9666c305692)
of the [Crystallography Open Database](https://crystallography.net/cod/browse.html).
The curators required matching accession and publication records,
diffraction observations, a wavelength, a refinement residual and
ordered sites. They compared the expanded heavy atoms with the
reported formula and number of formula units per cell. Checks included
the [Retraction Watch data](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/).

Two connectivity screens used margins of 0.22 and 0.45 Å above the sum
of covalent radii. Both had to find the same dimension, two or three.
A second enumeration omitted direct metal contacts and checked that
metals and organic bridges alone span at least two directions. The
bridge had to bind distinct metal sites or images and contain at least
two carbon atoms and a C–C or C–N bond. This excludes some genuine
frameworks, including those with only single-carbon linkers.

The checks for earlier use covered the original and cleaned structures
when available. The curators compared the older samples, fixtures and
investigations by accession, article, family, composition, reduced cell,
distances and connectivity. They also checked the composition of the
framework without guests and its connectivity without terminal branches.
These screens can exclude distinct materials or miss undocumented aliases.

The draw allowed one deposit per family and publication. It used the
same matching priorities as the fifth assessment with the seed
`PORMAKE-sixth-c3374659`. No coordinates or solvent molecules were
removed. The development collection used solvent-cleaned structures.

After the checks, 2,207 records from 1,505 papers remained eligible.
The 950 selected deposits come from 950 papers and 950 distinct families.
The first replay exposed a provisional draw that imported the earlier
seed. The curators set it aside before any measurements, bound the
selection to the registered seed and kept the same eligibility table.
Independent optimization reproduced all 950 choices. Each selected
file matched its original CIF text.

The connectivity screen found 588 three-dimensional networks, including
95 with more than 200 heavy sites per primitive cell. Development had
955 and 253 respectively in 1,000 structures. Only three development
MOFs were classified as layers, compared with 362 in the new sample.
The comparison by building block type cannot account for that difference.
A separate check found possible detached nonmetal components in 479
deposits. Keep the deposited contents for every measurement.

### New COF models

The search revisited 157 unresolved tables and screened 95 further
leads from [Europe PMC](https://europepmc.org/). The curators checked
the original articles and supplements. Of 181 candidate models, 123
were excluded for earlier use, possible duplication, uncertain evidence,
incomplete tables or structural inconsistencies. The 58 remaining models
represent synthesized products from 36 papers. Seven came from the
expanded search. All 5,645 listed sites were checked against the source
tables. The coordinates were transcribed without optimization.

The sample contains 45 two-dimensional and 13 three-dimensional
networks. All contain nitrogen, none contains boron and one contains
metal. The 284 development COFs include 30 with boron and 28 with
metals. The median number of non-hydrogen sites in an expanded cell
is 147 in the new sample and 192 in development. Papers contribute
between one and four structures each.

The authors supported the models with powder diffraction. Multiple
arrangements can fit a powder pattern. The assessment tests the
reported coordinates and makes no claim that each position is unique.
The private records preserve the source tables,
exclusions and individual identities.

### Sixth assessment results

The [first draw](https://github.com/Sangwon91/PORMAKE/actions/runs/52800255806)
on `d4a83eec` found 154 of 200 errors. Even if tests found all five
replacements for equivalent changes, the total could only reach 159.
Five missed errors changed results on the separate set of structures.
Both counts failed limit 6. The sample stayed closed.

On `286062c7`, [draw 2](https://github.com/Sangwon91/PORMAKE/actions/runs/52852960202)
found 166 of 200 errors. None of the misses changed a comparison structure.
Limits 3–8 passed. The custodian then measured all 2,008 structures once.

The independent CIF check raised four exceptions and flagged a missing
C–K bond. One worker exceeded 600 seconds.

On `286062c7`, the [sixth assessment](../../../docs/handbook/stable.md#the-sixth-sample)
failed limits 1 and 2. Each row includes refusals. The intervals are
two-sided 95% Wilson intervals for individual structures.

| Group | Serious defects | Within 0.5 Å | Default refused | Still refused after retry | Build by type refused |
| --- | --- | --- | --- | --- | --- |
| Unknown MOFs | 6/950 (0.29–1.37%) | 654/950 (65.83–71.71%) | 2 | 0 | 152 |
| Development MOFs | 0/1,000 (0–0.38%) | 735/1,000 (70.68–76.14%) | 52 | 1 | 37 |
| COF powder models | 0/58 (0–6.21%) | 28/58 (35.93–60.84%) | 0 | 0 | 0 |

The MOF accuracy difference was 73.50% minus 68.84%, or 4.66 percentage
points. The fixed adjustment gave 7.53 points with an approximate 95%
interval of 3.75 to 11.20 points at the observed mix. The decision uses
the point estimate. The two MOF sets differ in connectivity and solvent
treatment. The intervals cannot correct for these differences.

| MOFs within 0.5 Å | Finite blocks | Rods or sheets | Unclassified | All |
| --- | --- | --- | --- | --- |
| Unknown layers | 136/298 | 56/64 | — | 192/362 |
| Unknown three-dimensional | 176/270 | 286/317 | 0/1 | 462/588 |
| All unknown | 312/568 | 342/381 | 0/1 | 654/950 |
| Development layers | 1/1 | 1/2 | — | 2/3 |
| Development three-dimensional | 477/707 | 219/247 | 0/1 | 696/955 |
| Development with unresolved connectivity | 20/25 | 17/17 | — | 37/42 |
| All development | 498/733 | 237/266 | 0/1 | 735/1,000 |

The independent connectivity screen classified the rows. The columns
use the units found by decomposition. The largest contribution to the
gap came from unknown layers with finite blocks. Only one development
layer had finite blocks, too few for a separate reference rate.

Among the COFs, 20 of 45 layers and 8 of 13 three-dimensional models
were within 0.5 Å. Weighting the 36 papers equally gave 44.68% compared
with 48.28% by structure. Leaving out one paper at a time gave 44.44%
to 50.91% by structure. The serious defect count stayed zero throughout.
The intervals above do not account for dependence within papers.

The sample is closed. Keep these measurements for diagnosis and regression
tests only. No later correction changes the result.

## The seventh sample

[Decision 0019](../../../docs/adr/0019-realistic-criteria.md) registers
one new draw for 1.0.0. The seed was `PORMAKE-seventh-33e14df8`. The
curators used the same [COD snapshot and screens](#original-mof-deposits)
as for sample six. Of the 757 MOFs, 464 were eligible but undrawn.
The other 293 had been held back only because the deposit or a linked
deposit masked solvent with SQUEEZE or smtbx. This treatment concerns
guests. The framework still had to pass the screens.

Each MOF comes from a different paper. No paper or family is shared with
sample six. The draw favors ordered structures with clear organic bridges.
There are 594 layers, only 163 three-dimensional frameworks and no COFs.
It gives little evidence for three-dimensional frameworks and none for COFs.

| File | SHA-256 |
| --- | --- |
| `mofs.sha256` | `d2d19dc73aeb15a1de21922a6ad918a56b11a8c096b3bf65be73f9681cba67aa` |
| `strata.json` | `aaff833136d6d532403e8f474a48ec1adb228d46dedafce4c5c60dc2b28f19e8` |

The manifest follows the fifth sample's format. The second file maps each
file digest to the independently screened dimension, 2 or 3. Both files
and all individual identities stay with the custodian. After limits 3–8
pass on the new commit, the custodian opens the sample once. Every file
counts. If limit 1 fails, the sample joins the known crystals and 1.0.0
needs a fresh draw.

### Seventh assessment results

On `f6a1d920`, limits 2 through 8 passed. The custodian then opened the
sample once. Limit 1 passed with 6 defects among 757 crystals, 0.79 %.
The exact one-sided 95 % upper bound is 1.56 %, so the true rate can be
above the limit of 1 %. The intervals are two-sided 95 % Wilson intervals.

| Group | Serious defects | Within 0.5 Å | Refused | Build by type refused |
| --- | --- | --- | --- | --- |
| Layers | 5/594 (0.36–1.96 %) | 444/594 (71.10–78.07 %) | 0 | 132 |
| Three-dimensional | 1/163 (0.11–3.39 %) | 127/163 (70.94–83.60 %) | 0 | 7 |

Five of the six defects appeared when `build_by_type` joined the blocks
again. In the sixth, the independent check could not read the source file:

- Two builds stopped with NumPy's `SVD did not converge`.
- One result had H and O atoms 0.60 Å apart.
- One stopped with `lattice image (5, 0, 0) has no CIF symmetry code`,
  after warnings that the cell is too small for its atoms.
- One stopped because two blocks would bond the same atoms twice.
- The check of one source file stopped with `'n' is not a valid Element`.

They are open. Corrections change the package, so they wait for 1.0.1.
The [report](../../../docs/releases/1.0.0.md) has all numbers.

## Known crystals for regression checks

The current [limit 2](../../../docs/handbook/stable.md#the-limits) uses
the original measurements of three groups. Development contributed
735 accurate builds in 1,000. Samples three through six together gave
2,525 in 3,800 MOFs and 340 in 647 COFs. All 2,900 MOFs from development
and samples three and four came from `structure_11660`. Restricting the
original comparisons to that folder changed neither result.

The manifests for the five public lists use sorted lines with the digest, two spaces,
the original file name and LF. The four private lists retain the
commitments of samples five and six. [The program](../../../.github/scripts/stable/limits.py)
records all nine manifest digests. Remeasurement cannot change any
earlier verdict or say how PORMAKE handles unseen crystals.

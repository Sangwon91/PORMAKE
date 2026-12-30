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
| Rods | 10 were among the 300 MOFs that served the development of `decompose`. 28 have a name that begins like that of a crystal of the development | `YOMVIG`: an internal error where two rods have the same middle (#96) |

Programs read all crystals of both sets during the development, and what failed was counted by
kind. No other crystal of the samples than those in the table led to a change.

## The third and the fourth sample

Both samples failed [limit 1](../../../docs/handbook/stable.md#the-limits). Keep the original counts
even when the fault lies in the check. Both lists are now for diagnosis only. The 18 reports in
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

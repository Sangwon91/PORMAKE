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
| `rods-test.txt` | 410 of the 805 with rods or sheets in any direction | CoRE MOF 2019, chosen by the hash of the file name |

These numbers say how unknown crystals come out only as long as nobody changes PORMAKE because of
these crystals. So do not look for errors here, but in other crystals. If you change
something because of one of them all the same, add it to this table:

| Sample | Known before the first measurement | Changed after a look at a result |
| --- | --- | --- |
| First | 4 of the MOFs were in the half of the rods and sheets that served the development. 4 others have a name that begins like that of a crystal of the development | `BIBBUL`: symmetry that is hidden by the turns of the linkers (#115). `22351N2`: a start that was left out too early (#117) |
| Second | 15 of the MOFs were in the half of the rods and sheets that served the development, and 9 are in `rods-test.txt`. 5 others have a name that begins like that of a crystal of the development | Nothing |
| Rods | 10 were among the 300 MOFs that served the development of `decompose`. 28 have a name that begins like that of a crystal of the development | `YOMVIG`: an internal error where two rods have the same middle (#96) |

Programs read all crystals of both sets during the development, and what failed was counted by
kind. No other crystal of the samples than those in the table led to a change.

# Data sources

> **At a glance**
>
> Every net, whatever its source, becomes a `NetDescription` first. A new source
> needs a reader that returns this object and nothing else. Everything behind it,
> including the check of the edges, works without a change.

## What is bundled

| Data | Place | Amount | Format |
| --- | --- | --- | --- |
| Nets | `src/pormake/database/topologies/` | 2404 | Systre `.cgd`, one net per file, named by its symbol |
| Node blocks and linkers | `src/pormake/database/bbs/` | 661 and 241, plus one cap | XYZ with `X` atoms and a bond list |
| Older files of 59 of them | `src/pormake/database/bbs_before_repair/` | 59 | The same, see [below](#blocks-that-lacked-atoms) |
| Rods, sheets and three linkers for them | `src/pormake/database/periodic_bbs/` | 1,694 rods, 405 sheets | The same, rods and sheets as extended XYZ with a lattice, and `index.tsv`, see [below](#rods-and-sheets-from-crystals) |
| Symmetry operations | `src/pormake/nets/space_groups.txt` | 755 settings of the 230 space groups | One setting per line: its symbols, a tab, its operations |
| Names of space groups | `src/pormake/nets/space_group_settings.txt` | 752 settings | One setting per line: the number of the group, its Hall symbol, its Hermann-Mauguin symbols |

`Database` finds the first two by file name. `load_periodic_block` in
`src/pormake/blocks/periodic_index.py` finds the rods and sheets, and `Database.get_bb` asks it
for names that are not among the ordinary blocks. In a folder of the user, a rod or sheet is
recognised by the `Lattice` and `pbc` of its file. The archive and the two name
lists next to the nets are not read by the package and are not in the wheel.

`src/pormake/nets/space_groups.py` reads the operations. The symbols and the order of the
operations are those of pymatgen, which older versions asked instead. The order decides the
slot numbers, so **never sort this file or replace it by the output of another program**.
`.github/scripts/list_space_groups.py` made it, and `make data-space-groups` compares it with pymatgen. What a
symbol without a setting means is decided in `with_default_setting` in `src/pormake/nets/net.py`.

CIF files use many more names. The second table has them, from pymatgen and with those of
older editions of the International Tables, such as `Cmca` for `Cmce` and `Fm3m` for `Fm-3m`. One
name can stand for several settings: `P21/c` is written for all axes and for `P21/n`. Then
`src/pormake/decomposer/cif_file.py` returns all that fit the cell, and
`src/pormake/decomposer/crystal.py` takes the one that suits the atoms. Hall symbols are compared with
their blanks, because `P 32` is another group than `P 3 2`.

## How a net is found

`Database.get_topology(name)` in `src/pormake/database/__init__.py` looks in this order:

1. `<name>.cgd` in `topo_dir`, which is the bundled directory unless the user
   gives another one.
2. The files of RCSR: nets, then layers, then rods, first in the cache and then on
   the network. `Database(download=False)` skips this step. With
   `Database(rcsr_files=...)`, the given files are searched instead, and neither the
   cache nor the network is touched.

A bundled file wins over RCSR because its slot numbers are fixed. RCSR may list
the atoms of a net in another order tomorrow.

If no source has the name, `TopologyNotFoundError` suggests similar names. It is
a `KeyError`. If RCSR is needed but cannot be reached, the error is a
`RcsrError`, so that a script can tell "no such net" from "no network".

`Database.find_topologies(coordination_numbers)` searches the same places, but does not need
RCSR: without a network, it warns and searches the files at hand. It reads descriptions, and
builds a `Topology` only for rods and for records that list no edges, to leave out those that
contradict themselves. `rank_nets` in `src/pormake/ranking/nets.py` starts from this list. Six bundled nets are there twice, with an old name and with that of RCSR, and nine more
as soon as RCSR is at hand (`RCSR_NAMES` in `src/pormake/database/net_search.py`). Both names load, but the search gives
only the one of RCSR. Three nets are listed although they do not load, because finding
out would take a second or more for each search: `kpc-a`, `laf` and `qyc`.

## RCSR

RCSR publishes its whole database as three text files. There is no address for a
single net. On the first use of a net that is not bundled, `RcsrClient` in
`src/pormake/nets/rcsr.py` downloads the files it needs, in search order:

| File | Content | Size | Nets on 2026-12-24 |
| --- | --- | --- | --- |
| `3dall.txt` | Nets | 4.5 MB | 3754, of which 3751 load |
| `2dall.txt` | Layers | 0.1 MB | 247, of which 232 load |
| `1dall.txt` | Rods | below 0.1 MB | 40, of which 32 load |

Of these 4041 nets, 1653 are not bundled. 26 do not load by name alone. 14 of them
contradict themselves. The other 12 fit two numbers of interpenetrating nets, and load
when the user gives the number, as in `database.get_topo("sql-ww", copies=2)`. Both
groups are listed in [purpose.md](purpose.md#known-limits).

The files come from the GitHub mirror of RCSR and, if this fails, from
`http://rcsr.net/data/`. The second address has no HTTPS because the server
refuses it; a warning tells the user when a file came from there. Its files may also be
older, so it is asked only for files that are missing or damaged, or that came from it.

**Cache.** The files are kept in the first of these directories that is defined:

1. `PORMAKE_CACHE_DIR`
2. `$XDG_CACHE_HOME/pormake`
3. `~/Library/Caches/pormake` on macOS, `%LOCALAPPDATA%\pormake` on Windows,
   `~/.cache/pormake` elsewhere

A cached file is used for ever. Only `Database.update_topologies()` asks RCSR for
a newer one. Results therefore do not change while a study is running. If the main server
does not answer and a good copy exists, the copy stays and the update ends with a
`RcsrDownloadError`.

If the directory cannot be written, a warning says so and the data is used from memory
until the program ends. Next to each file, `<file>.etag` holds the address it came from
and the version mark (ETag) of that server. The mark is sent to this address only, so
that a file of the second server never passes for the current one of the first.

**Failure.** A failed download is not repeated for five minutes in the same process,
because a script may ask for many names. This holds for all `Database` objects together. `Database.update_topologies()` tries again at once. The time limits
are in [numerics.md](numerics.md#limits-of-downloads-and-of-the-web-page).

**Offline.** With `PORMAKE_OFFLINE` set to anything but an empty text or `0`, no
connection is opened. Cached nets still work; others raise `RcsrOfflineError`.

**Given files.** `Database(rcsr_files=...)` takes the three files, or some of them, as paths or
as text. This is for programs that cannot open a connection themselves, such as Python in a
web browser. The content tells which file it is: no record of one can be read as a record of
another. A file must end with the end marker of RCSR, like a download, because a file that was
cut off can still hold thousands of good records. Nets that are not in the given files are
unknown; nothing is fetched for them, so that the result does not depend on the network.

### Corrections

Some records of RCSR contain misprints. `_ERRATA` in `src/pormake/nets/rcsr_format.py`
lists the wrong text and the right text by net symbol. A correction is applied
only while the record still contains *all* the misprints listed for it. When RCSR
repairs a record, the entry stops having an effect.

For a net or layer, a correction is accepted only if the corrected record
reproduces the published coordination sequences, has the number of interpenetrating
nets that its symbol tells, and has edges of nearly equal length. RCSR gives no
sequences for rods. There, every edge center must lie halfway between two nodes, and every node
must get its coordination number.

`src/pormake/nets/tests/test_rcsr_format.py::test_known_misprints_are_corrected` protects the
corrections.

### Edges that a source leaves out

RCSR lists the midpoints of edges, not their ends, and for layers it lists no
edges at all. `missing_edges.infer_edges` then searches for the shortest edges that
reproduce the coordination numbers, the coordination sequences and the number of
interpenetrating nets. The number is checked separately, because the sequences are the
same for one net and for several copies of it: without it, `dia-c5` would load with
three nets instead of five.

RCSR tells the number for most records. A record without the keyword "weaving" is one
net. A symbol that ends in `-c` and a number, such as `dia-c5`, has this many. The names
of some rods say it in words, such as "8-thread weave". For the others,
`NetDescription.copies` is `None`.

A listed midpoint is trusted first. If several edges share it, one of length 1 is
preferred, because RCSR scales its nets to such edges. If the midpoint leads to no
consistent net, the shortest edge that fits the published numbers replaces it, and the
log says so. A wrong midpoint can also give a consistent net by accident. If the number
of nets is unknown and clearly shorter edges fit as well, the record is refused when they
give another number, and a warning is logged otherwise. If a source lacks the sequences or the number of nets, the shortest
solution is accepted only when no different net fits almost as well. The reasons are in
[ADR 0001](../adr/0001-connectivity-from-symmetry.md#decision), and
[architecture.md](architecture.md#what-the-check-of-a-net-does-not-show) says what the
check cannot see.

## Systre files

`Topology.write_cgd` lists a full cell. Inside the record a comment starting
with `# PORMAKE_TYPES` holds the integer types of all nodes followed by the
negative classes of all edges, in file order. PORMAKE checks the count, range,
degree of each node type and end types of each class. Other readers can ignore
the comment. Without it the source and its symmetry determine the types.
For a saved decomposition each entry of `nets` in `decomposition.json` can
have a `blocks_by_type` recipe. It names a topology file and lists the
`[type, filename]` pairs for nodes and linkers. Convert a pair of end types
from a JSON array to a tuple before using it as a dictionary key.

`src/pormake/nets/cgd.py` reads the `CRYSTAL` records that Systre reads: all synonyms of the
keywords (`VERTEX` for `NODE`, `BOND` for `EDGE`), fractions such as `5/8`, layers in plane
groups and rods in the line groups `op1` and `opm`, and space group symbols in short or
old form (`P21/c`, `Fm3m`). Either end of an edge can be the label of a node. Lines with
`COORDINATION_SEQUENCE` (or `CS`), one per node, are compared with the finished net.

A file without any edges means that every node is joined to its nearest neighbors, as
many as its coordination number says. `NetDescription.nearest_neighbors` carries this
meaning. If the next neighbor is not at least 2 % farther away than the last one, the
file does not tell which one is meant, and is refused with the advice to list the
edges.

> **Note**
>
> A line that starts with a letter always starts with a keyword. If a list of nodes or
> edges continues on the next line, a label at the start of that line must be quoted:
> `"V2" 4 0.5 0.5 0`.

A Systre file does not say how many interpenetrating nets it holds. If its edges list
both ends, nothing is open. If it lists only midpoints (`EDGE_CENTER`), the edges are
searched for as in RCSR data, and the user can say the number:
`Topology("my.cgd", copies=2)`. The number never overrules the edges; a wrong one is
refused.

## Site occupancy in a crystal

When the CIF omits `_atom_site_occupancy` or gives `?` or `.` for a site,
`decompose` assumes full occupancy. A supplied column needs one entry per
site. A measured value such as `0.45(3)` gives an occupancy of 0.45.
Invalid values such as `nan` or a negative number stop the read and the error
names the site. A site with occupancy 0 is left out.

## Building block files

The first line of an XYZ file is the number of atoms. The second is a comment, one
line per atom follows, and `X` marks a connection point. After the atoms, each line
`i j type` is a bond; indices start at 0 and the types are `S`, `D`, `T` and `A`.
Without a bond list, atoms closer than 1.2 times the sum of their covalent radii
are bonded with type `S`.

A bond to `X` carries the type of the cut bond. Both ends must agree for a new
joint to keep that type. If several bonds between an atom and the same `X` would
need different types, the block lists them as single. When rebuilding the original
crystal, the decomposer has the individual atom pairs and restores their types.

The lists of the bundled blocks have no bonds between metal ions that only share an O, N or F
atom, such as Na–Na at 3.4 Å. The limits are those of [`decompose`](numerics.md#taking-crystals-apart),
and `tests/test_periodic_bundle.py` checks them. The two metal atoms of a paddlewheel share no
such atom and stay bonded. The guess for a file without a list knows no such limit, so write
the list if a block has several metal ions.

For a finite block with several bonds at a point, put `pormake=joint-bonds` in
the comment and list each bond to the same `X`. If atom 4 has two different
partners across point 9, list `4 9 S` twice. The marker requires a bond list.
Without it a point uses only the nearest listed atom relative to its covalent
radius. Older files can list several nearby atoms because the bonds were
guessed from distances.

A block cut from a crystal also records the two ends of each cut in the
comment. For example, `pormake_partners=C.N-Fe/N.C-Cu` says that the carbon
of a cyanide was bonded to iron and the nitrogen to copper. Dots introduce
the other neighbors of each atom within its block, in alphabetical order.
Slashes separate points in the order of the `X` atoms. Commas separate
bonds at one point in the order of the bond list. An empty group means
that a point has no record. In `Ag-C~N` the representative copy had a C
neighbor and a second copy had N. Further elements after `~` give the
partners in the remaining copies, always in the same order.
When editing a file, keep the bonds and entries in the same order,
especially for two atoms of the same element. Remove the entry if the
original cuts no longer apply. Older files and the bundled blocks give
no preference for partners.

A partial charge can follow the coordinates as a fifth value in the line.
It must be finite. The reader names the line of a bad charge. The writer
checks the charges again before it opens the output file.

Rods and sheets add `Lattice` and `pbc` in the comment line: `pbc="F F T"` is a rod
along the third lattice vector and `pbc="T T F"` a sheet along the first two. The
docstring of `src/pormake/blocks/periodic_block.py` has the details. All bundled ones name
the published crystal they were cut from in `source=`.

### Bond types

Each bond type must be one word of printable ASCII characters, since other programs
lose the rest from a CIF file. PORMAKE refuses anything else, such as `σ` or NUL,
before opening the output file. Unusual printable types give a warning.
PORMAKE copies the types into the CIF file. They do not affect the geometry,
but a program that assigns a force field can use them. The bundled files
give single (`S`), double (`D`), triple (`T`) and aromatic or delocalized
(`A`) bonds. The reader still gives every bond it guesses type `S`.

`.github/scripts/assign_bond_types.py` works from the listed pairs, including
their nearest images in a rod or sheet. A ring must close in the same cell.
The program finds conjugated rings and groups, then assigns the remaining
double and triple bonds together. It fills as many valences as possible,
preferring shorter bonds when there is a choice. Review the proposed changes
and every atom it reports. A crystal can lack hydrogen or have a wrong element.

- Bonds to metals, hydrogen and `X` are single. A cut counts as one bond.
  On a donor oxygen it can stand for a contact to a metal.
- Aromatic rings have `A` throughout, including shared edges and the bridges
  of porphyrins. The external bonds of a methyl group or an ether are single.
  A carbonyl has `D`, even in a cyclic imide.
- A carboxylate with equally coordinated oxygen atoms has two `A` bonds,
  whether it bridges two metals or chelates one. Otherwise the less coordinated
  oxygen has `D`. The oxygen with hydrogen in an acid has `S`.
- Nitro groups and nitrates use `A`. For phosphonates and sulfonates, assign
  one and two double bonds respectively, starting with free oxygen. Use `A`
  when equivalent oxygen atoms share a double bond. A chelating sulfonate
  can share it over all three.
- Alkenes, imines and azo groups have `D`. Both bonds of an azide or
  thiocyanate have `D`. Cyanides, nitriles and alkynes have `T`.

Before applying these rules to rods and sheets we checked the 903 finite
blocks. Of 37,071 labels, 36,831 agreed. The other 240 in 40 files were
corrected. The [changelog](../../CHANGELOG.md#corrected-building-blocks)
lists the names. In `N28` and `N353` the three long bonds to the central
carbon fit a triarylmethyl radical. In `R1594` and `S322` the terminal C–O
bond is single whether the oxygen is phenolate or lacks its hydrogen.
No charge or missing atom is inferred in the file. The periodic index
depends on the atoms and pairs but does not use bond types.

## Rods and sheets from crystals

`R1`, `R2` and so on are rods, `S1`, `S2` and so on sheets. A program cut them from the crystals of
CoRE MOF 2019 in the version without solvent ("ASR", version 1.1.0,
[doi:10.5281/zenodo.3370144](https://doi.org/10.5281/zenodo.3370144), CC BY 4.0). Each is from a crystal
that PORMAKE has built again from its blocks, see
[ADR 0013](../adr/0013-rods-from-public-crystals.md). 3,295 crystals with rods or sheets were read, and
3,129 of them passed.

`find_periodic_blocks` in `src/pormake/blocks/periodic_index.py` finds them by elements, connection points,
net and linker. It reads `index.tsv`, never the blocks:

| Column | Meaning |
| --- | --- |
| `name`, `kind` | `rod`, `sheet`, or `linker` for a finite block between them |
| `formula`, `connection_points`, `periods` | For one period; the lengths in ångström |
| `nets` | In which nets its copies are joined, the most common one first. Sheets on top of each other are the net `stack`, which `pormake.stack` makes. Empty if these nets have no name in RCSR |
| `linkers` | Which bundled linkers join it to others, `E…` or one of the three in this table. Most crystals have linkers that are not bundled |
| `crystals` | In how many crystals it was found. Measurements of one compound, whose refcodes differ in the digits, count once |
| `refcode`, `doi` | The crystal that it was cut from, and the article about it. 309 have no DOI, because no open table has it |
| `source` | The name of that crystal in its collection, for every block: a refcode, a COD number or the name of the file |
| `hydrogen`, `twins` | Which blocks have the same atoms apart from hydrogen, and whether this one is `complete`, `incomplete` or `unknown`, see [below](#hydrogen-that-is-missing) |
| `combinations` | Which of `nets` and `linkers` go together, as `net:linker`, see [below](#what-can-be-built) |

The DOIs are from the table of CoRE MOF 2019 and, for most crystals, from the file `doi_refcode.json` of
FAIR-MOFs ([doi:10.5281/zenodo.13254307](https://doi.org/10.5281/zenodo.13254307), CC BY 4.0). Both licenses
ask to name the source, so the header of every file does. Leave it there if you copy a block.

Two things to know before you use one:

- **Solvent is gone**, also water that was bonded to metal atoms. Such an atom has an open side.
- **The names are for good.** Scripts of users have them. A block that turns out to be wrong is taken out, and its
  name is not used again. `removed.tsv` has the names, the reasons and the right block if there is
  one. The error about such a name repeats it.

### What can be built

A crystal with a rod, a net and a linker does not mean that these three make a structure. It can have a second linker,
or the rod is bent there in another way. So `make data-combinations` builds each rod and sheet on each of its nets
with each of its linkers, and writes those that leave no [doubts](verification.md) into the column
`combinations`. This gives 470 of 713 pairs. `find_periodic_blocks` puts them first if it is asked for a net or a linker.
A combination that is not in the column can still be right for you: `PeriodicBuilder` says what is wrong with it.

`make data-rods` keeps the column. Run `make data-combinations ARGS="NAME..."` for new blocks, and without names after a change of
the way in which rods and sheets are joined. `make check-combinations` builds those in the column again and fails
if one is lost; the weekly job does this.

### Atoms that cannot be

A crystal can be built again from its blocks and still have wrong atoms, because the blocks have the
same mistakes. So `.github/scripts/judge_blocks.py` looks at each block by itself. It asks for composition
and bonds, not for accuracy: a block whose atoms are right but lie a little off stays. Where they lie
farther off than the error of a crystal, two places of an atom are mixed, and it goes.

- Atoms are not nearer than any bond between them, and oxygen or fluorine atoms not nearer than
  1.7 ångström. Otherwise they are two places of one atom.
- C, N, O, P, S and others have no more neighbors than bonds, and no angle below 75 degrees.
- Carbon has the shape that goes with its number of neighbors. If one is missing, it is hydrogen.
- A carboxylate has C–O from 1.08 to 1.48 ångström and an angle of at most 150 degrees. Carbon next to a
  double bond is flat, and a ring of three atoms has single bonds.
- Carbon on a metal atom has a triple bond, or belongs to a ring on a metal that forms such bonds.
  Otherwise it is oxygen or nitrogen.

Of the first 2,240 blocks, 138 were taken out, four of them by hand. 26 only lacked hydrogen whose place
is certain, and got it: `note=` in the file says so. Hydrogen is certain in CH, CH2, NH2 on a metal atom and
phosphite, but not in a methyl group, which can turn.

How good the rules are was measured with mistakes put into blocks that are right:

| Mistake | Found |
| --- | --- |
| A second place for an oxygen atom, 0.7 to 1.4 ångström away | 833 of 833 |
| No hydrogen on CH, CH2 or CH3 | 330 of 330 |
| Carbon in the place of oxygen, in a carboxylate and between metal atoms | 730 of 746 |
| Nitrogen in the place of oxygen between metal atoms | 76 of 109 |
| Carbon in the place of nitrogen in a ring | 98 of 188 |
| No hydrogen on NH2 | 10 of 21 |
| Nitrogen in the place of CH in a ring | 0 of 191 |

Of the 891 ordinary blocks tested then, nine were refused. Six of them are [doubtful](#blocks-that-are-doubtful). The
others, `E131`, `N210` and `N546`, have the right atoms, a little farther off than the rules allow.
If all hydrogen on C, N and P is taken from the 865 blocks that have it, 664 get it back completely,
half of them within 0.02 ångström and 95 of 100 within 0.27. No block gets too much.
Two things are not judged, because nothing in the file tells: hydrogen on oxygen and lost
solvent.

### Hydrogen that is missing

`R11` and `R52` are the rod of MIL-53(Fe), but only `R52` has hydrogen on the oxygen atoms between the iron
atoms. `.github/scripts/hydrogen_twins.py` finds such twins by laying the blocks on each other without
hydrogen, and compares the charge that the metal atoms need with their usual oxidation states:

- `complete`: the charge is usual, as Fe(III) in `R52`. `R1` of MIL-47 has V(IV) and no hydrogen,
  and `R402` has V(III) and hydroxide. Both exist, so both are complete.
- `incomplete`: the charge would be too high, as Fe(IV) in `R11`, and a twin is complete.
- `unknown`: anything else. In `R1550`, the charge could be from Co(II) and Co(III) side by side.

`find_periodic_blocks` lists the complete one before the other, even if fewer crystals have it. A
block without twins can lack hydrogen on oxygen as well, and the index does not say so.

To add blocks of other crystals, fill one or several `pormake.decomposer.Library` folders and run
`make data-rods ARGS="FOLDER..."` (`.github/scripts/add_periodic_blocks.py`). It checks new and old blocks, keeps all names and writes the index again.
`tests/test_periodic_bundle.py` runs the same rules over all blocks. If you find a wrong block that they do
not see, add a line to `removed.tsv` and run `make data-rods`.

An `X` stands on the bond that will join the two blocks, at the covalent radius of its
atom: 0.75 ångström from a carbon atom, so that two of them make a bond of 1.50. It
points away from the other bonds of the atom.

Blocks from crystals are slightly irregular, and stay so: averaged over their point groups, they
make structures more symmetric, but agree no better with crystals. Only the paddlewheel `N409`
is averaged, because HKUST-1 and many examples are built with it. Its arms were 3.24 and 3.34
ångström long, at 89 and 91 degrees, although all four are equal in HKUST-1 (3.25). Now it is an
exact square, and no atom moved by more than 0.1 ångström. `BuildingBlock.find_symmetry` tells
what other blocks would be.

The blocks `N_tetrahedral_...`, `E_oxide` and `E_...imidazolate` are for zeolites and ZIFs.
They were made from the mean bond lengths and angles of several crystals, which the comment
line of each file names. Only their shape is given. The angle between two nodes, and so the
cell, follows when the blocks settle.

### Two donors at one point

Each of these linkers holds two metal atoms. Two donors hold each metal.
The molecules are planar with D₂h symmetry. The bite is the distance
between donors at one end. The last column gives the distance from the
center of the linker to either X. Both are in ångström.

| Linker | Formula | Geometry | Bite | Center to X |
| --- | --- | --- | ---: | ---: |
| `E_oxalate` | C₂O₄ | CUNQOT, DUQCAU, TIQFIJ | 2.676 | 1.626 |
| `E_dioxidobenzoquinone` | C₆H₂O₄ | Mn and Cd salts | 2.633 | 2.860 |
| `E_fluoranilate` | C₆F₂O₄ | La fluoranilate and the two Ba salts | 2.658 | 2.880 |
| `E_chloranilate` | C₆Cl₂O₄ | Ba chloranilate | 2.644 | 2.867 |
| `E_bromanilate` | C₆Br₂O₄ | Ba bromanilate | 2.669 | 2.881 |
| `E_bipyrimidine` | C₈H₆N₄ | DEQFOU, POYPAW | 2.672 | 1.734 |

The six-letter codes are crystals in [CoRE MOF 2019](https://doi.org/10.1021/acs.jced.9b00835).
In the three oxalates the C–C bonds measure 1.554, 1.550 and 1.532 Å.
In 2,2′-bipyrimidine the rings are 1.462 and 1.480 Å apart at the central bond.
The drawings average equivalent atoms on both sides. C–H is 0.96 Å.

The dianion of 2,5-dihydroxy-1,4-benzoquinone has two short chains of
delocalised bonds joined by two long single bonds. Table IV for the
[Mn and Cd salts](https://doi.org/10.1515/znb-1986-1204) gives 1.523 and
1.531 Å for the long bonds. Table IV for the
[Ba salts](https://doi.org/10.1515/znb-1986-1203) gives 1.516 and 1.547 Å.
Each drawing uses the mean of equivalent lengths and angles. For fluoranilate the
long bond (1.527 Å) and mean C–O (1.269 Å) come from a
[La fluoranilate](https://doi.org/10.26434/chemrxiv-2024-dhs71). Its angles and
short C–C bonds use the average of the two Ba salts. The C–F length of 1.336 Å
is the middle of the range in
[decafluorobenzophenone at 100 K](https://journals.iucr.org/c/issues/2025/10/00/op3037/).

For a metal on the symmetry axis, mark each bond at the covalent radius
of its donor, 0.66 Å from O or 0.71 Å from N. X is the mean of the two
marks. The reference lengths of 2.10 Å for M–O and 2.12 Å for M–N are
typical of six-coordinate metals. A change of metal can change the bite angle.

In a crystal, `decompose` puts X at the mean of the actual bond midpoints, so
the arm of the metal atom is half of its distance to the middle of the two donors.
A linker that takes the place of another one there gets the same distance, wherever
its own X lies: `find_moves` in `src/pormake/rods_sheets/block_net.py` moves its X
for the search. This applies when both bonds go to the same metal atom, and to
linkers of other crystals and of users as well.

With oxalate exchanged for 2,2′-bipyrimidine in KIRFIA, Cu–N is 2.05–2.13 Å
(2.05–2.07 in DEQFOU). With `E_dioxidobenzoquinone` in WECBOX, Mn–O at the new ligand
is about 2.18 Å (2.168 in Table V for the Mn salt). The latter build has
an overlap elsewhere. Agreement of bond lengths alone cannot rule that out.

### Three chelates in a layer

On `hcb`, put one of the following nodes on each vertex and one metal
on each edge. The metal has two connection points, each bonded twice
to the same atom. `N_bischelate_Cu` projects the arms of `N_square_Cu`
onto the bisectors of two opposite pairs of bonds, multiplying their length
by cos(45°). For `N_bischelate_Ni` the starting length is the
[Ni–N distance of 1.84 Å in Ni₃(HITP)₂](https://doi.org/10.1021/acscatal.7b02647)
less the nitrogen radius. Ordinary square nickel sites in the database
include octahedra that lost two solvent molecules.

These are ideal planar models. The benzene rings have C–C of 1.40–1.44 Å.
The C–N, C–O and C–S lengths are 1.36–1.37, 1.30 and 1.74 Å, and the
N–H length is 0.86 Å. The points use the same construction as the linkers
with reference lengths of 1.84, 1.95 and 2.20 Å and a sulfur radius of 1.05 Å.
The comparison is of the repeat in the plane. It says nothing about stacking.

| Node | Metal | Built a (Å) | Published a (Å) |
| --- | --- | ---: | ---: |
| `N_hexaiminotriphenylene` (HITP) | Ni | 21.57 | [21.75](https://doi.org/10.1021/ja502765n) |
| `N_hexaoxidotriphenylene` (HHTP) | Cu | 21.43 | [21.2](https://doi.org/10.1038/s41467-019-12857-4) |
| `N_hexaiminobenzene` (HIB) | Ni | 13.28 | [13.5(2)](https://doi.org/10.1021/jacs.7b07234) |
| `N_hexaoxidobenzene` (HHB) | Cu | 12.96 | [13.1](https://doi.org/10.1021/acs.nanolett.3c04125) |
| `N_hexathiolatotriphenylene` (HTTP) | Ni | 23.20 | No comparison |

### Nodes of one atom

A node of one atom needs no file. If `Database` finds none with the name
`N_<coordination>_<element>`, `src/pormake/blocks/single_atoms.py` makes the block: the connection
points are at the corners of the ideal polyhedron. Files come first, so the tetrahedral atoms
above keep the distances of the crystals that they name.

How far the points are from the atom is measured. `src/pormake/blocks/metal_bonds.py` has the
median lengths of the bonds from 46 metals to the nitrogen and oxygen atoms of linkers, by
coordination, from the 11,029 crystals of CoRE MOF 2019 (see above) that are not in
[`tests/data/samples`](../../tests/data/samples/README.md). The covalent radius of nitrogen or oxygen is taken
off. The lengths agree with the sums of the radii of ions by Shannon within 0.06 ångström. The covalent radii
of the metals themselves do not: with them, bonds of zirconium, titanium and the lanthanides were too long by
0.2, and those of zinc, cobalt, nickel and cadmium in an octahedron too short by as much. To measure again:

```bash
make data-metal-bonds ARGS="core-mof-2019-asr --leave-out tests/data/samples/*-{first,second,test}.txt"
```

The table is older than the third and the fourth sample, so their crystals are part of it.

For another coordination of the same metal, the one with the closest number of neighbors counts.
Metals that are not in the table, such as platinum, have their covalent radius.

`C_water` is a cap for metal atoms, see [Defect and cap](domain.md#defect-and-cap). The oxygen
atom is at its covalent radius, 0.66 ångström, from the connection point. With a node of one atom
on the other side, the bond is that of the crystals: 1.94 ångström for zinc in a tetrahedron, 2.10 in an
octahedron, and 2.19 for zirconium with eight neighbors.

### Which atom a linker ends on

Most linkers end on a carbon atom, and most nodes on the carbon atom of a carboxylate.
These linkers end on a nitrogen atom instead, which binds the metal itself: `E_pyrazine`,
`E_pyrimidine`, `E_bipyridine`, `E_dipyridylethylene`, `E_dipyridylethane`,
`E_dipyridylacetylene`, `E_dipyridylbenzene`, `E_dichloroimidazolate` and the
`E_...imidazolate` above. Use them with nodes of one metal atom, such as
`N_octahedral_Fe`. On a carboxylate, they would give its carbon atom a bond to nitrogen.

The first eight come from
[PORMAKE_v2](https://github.com/geonho42/PORMAKE_v2), which is under the MIT license too. The bonds
of rings are marked aromatic here. The other organic blocks of that collection are left out on
purpose. They end on the atoms that bind the metal, mostly the oxygen atoms of
carboxylates, and the nodes of this package have these atoms already: a script that
combines all linkers with all nodes would get carbonates instead of carboxylates.

### Blocks that lacked atoms

Many bundled blocks were cut from published crystals, whose files often leave out
hydrogen atoms. After 0.2.3, all blocks were checked and compared with units of published
crystals, and 59 were completed: 57 with hydrogen atoms, `N356` and `N448` with
oxygen atoms. `src/pormake/database/tests/test_repaired_blocks.py` lists them with the number of
atoms. These rules were kept, and hold for the next one, too:

- A block is changed only if its bond lengths ask for the atoms and crystals with the same unit
  or the known chemistry agree. All others went into the list of doubtful blocks.
- No other atom moves, and the new atoms and their bonds follow the old ones, since
  scripts use the indices. The exceptions are 16 hydrogen atoms: where a CH₂ or CH₃ group
  had one hydrogen atom too few, the others were in a plane with the carbon atom, and two
  O–H bonds of `N655` were 0.57 ångström long.
- Hydrogen atoms get the bond lengths that other blocks from X-ray structures have: 0.85 on
  oxygen, 0.86 or 0.91 on nitrogen, 0.96 or 0.97 on carbon, and 0.97 on the acids of `N655`.
- A water molecule on one metal atom is flat with the bond to the metal, which keeps the most
  symmetry, and is turned to where it has the most room. In crystals, it is mostly tilted:
  the median angle M–O–H is 111 degrees in 146 molecules, and 126 here.
- Four of the eight central oxygen atoms of `N419`, `N490` and `N510` are hydroxides. They are
  the four that are farthest out of the plane of their metal atoms, and no two of them share an
  edge of the cluster. `N419` has the symmetry T_d.
- A terminal oxygen atom is a water molecule if its bond is long. `N9` and `N354` got three
  of them. Such a cluster has the charge +1. In materials like MIL-100, one of the three is
  hydroxide or fluoride instead, but nothing in the block tells which. In `N134`, the oxygen atom between
  the three nickel atoms stayed oxide, which gives the charge −2. It may be hydroxide.

`Database(repaired=False)` takes these blocks from `bbs_before_repair`, where they are without the
added atoms. Their connection points are the corrected ones, so they are not the files of 0.2.3.
`N138`, `N510`, `N634` and `N659` have bonds there between metal ions that only share an oxygen
atom.
The list of names, the web page and the command do not know this folder.
`pormake.decompose` compares with the complete blocks: a crystal whose file lacks these
hydrogen atoms gets no block name, and the unit has the remark `N419 with 4 hydrogen atoms less`.
**Never change a file in it**, and put the old file there when you complete another block.

### Blocks that are doubtful

`src/pormake/blocks/tests/test_block_data.py` checks bond orders and lengths in
all blocks and directions in the 903 finite blocks. It names the exceptions.
In the following ones something is wrong or
missing, but the file does not tell what the right structure is, so they are left as
they are. Do not take a composition or a charge from them.

| Blocks | What is in doubt |
| --- | --- |
| `N18`, `N66`, `N69`, `N73`, `N95`, `N122`, `N169`, `N177`, `N179`, `N182`, `N226`, `N233`, `N268`, `N269`, `N272`, `N275`, `N287`, `N305`, `N326`, `N329`, `N348`, `N380`, `N391`, `N401`, `N432`, `N478`, `N508`, `N541`, `N554`, `N582`, `N583`, `N589`, `N602`, `N619`, `N624` | Oxygen atoms on metal atoms have fewer hydrogen atoms than their bond lengths suggest: they may be oxide, hydroxide or water. `N18` has a hydroxide with two hydrogen atoms, too |
| `N209`, `N261`, `N273`, `N363` | It is not known which oxygen atoms of acids or of methanol hold hydrogen |
| `N327`, `N332`, `N395`, `N428`, `N476` | The molybdenum atoms have an empty place where such clusters have another oxygen atom |
| `E74`, `E103` | Rhodium or iridium is bonded to one carbon and one nitrogen atom only, so its other ligands are missing |
| `N26`, `N320`, `N370`, `N647` | Oxygen atoms of several positions of a disordered crystal are all there, or averaged. In `N26`, two are 1.73 from chlorine |
| `N71`, `N191`, `N207`, `N565` | Some distances are impossible. `N71` has C=O of 1.49 and a C–C bond of 1.25, `N191` has Li–O of 1.27, and `N207` C–C from 1.20 to 1.78 and carbon atoms without all their neighbors. The methoxide groups of `N565` lack a hydrogen atom each, but their carbon atoms are only 2.56 apart, which leaves no room for it |
| `E122`, `N206`, `N293`, `N426`, `N640` | Probably another element: carbon for nitrogen in `E122` and `N293`, and cadmium with bonds that are too short for it in the others |
| `N160` | Both nitrogen atoms of a pyrimidine ring have hydrogen |
| `E183` | It is complete only if the bonds at its connection points are double bonds |

In these the atoms are complete, but some lengths are off. Do not take bond lengths from
them.

| Block | What does not fit |
| --- | --- |
| `N21` | The Zr6 core is too small: neighboring Zr atoms are 3.1 to 3.3 apart, against 3.5 in `N14`. C–O in the carboxylates is 1.42 |
| `E114` | C–C from 1.207 to 1.53 in a six-membered aromatic ring. Each carbon has three neighbors. The two ring bonds remain aromatic |
| `N52` | Disorder: C–O from 0.97, C–C in rings from 1.26 to 1.53 |
| `N404` | C–C up to 1.67 |
| `N595` | C–N in one ring from 1.18 to 1.60 |
| `N696` | C–O of 1.06 |
| `E223` | One connection point is only 0.61 from its oxygen atom, whose direction the file does not tell |
| `N356` | One connection point is 0.67 from its carbon atom instead of 0.75 |

## How to add a net source

Follow these steps for another file format or another database.

1. **Write a reader** in a new module of the group "Readers", next to
   `src/pormake/nets/cgd.py`. It takes text and returns a list of `NetDescription`. It
   raises `NetFormatError` with the file and line for text it cannot read. It does
   not generate symmetry copies and does not look for neighbors.
2. **Fill in what the source knows** and leave out what it does not know. Give
   `endpoints` if the source has them. Give `coordination_sequence`,
   `multiplicity` and `copies` if it has them, because the edges are checked against
   them. Leave `copies` at `None` if the source does not tell the number. Set
   `nearest_neighbors` only if a source without edges means that. Use
   `with_default_setting` from `src/pormake/nets/net.py` for the space group symbol, since
   some groups have two settings.
3. **Test one net of each kind** against numbers that the reader did not produce,
   as `src/pormake/nets/tests/test_connectivity.py` does.
4. **Connect it.** `Topology.from_net` is enough for a file that the user opens. If
   the source should also answer to names, call it from `Database.get_topology`
   *after* `topo_dir`, and decide explicitly whether it comes before or after RCSR.
5. **If it needs the network,** put the client next to `src/pormake/nets/rcsr.py`, honour
   `PORMAKE_OFFLINE`, and extend the invariant in
   [architecture.md](architecture.md#invariants).

This is all that a reader has to deliver:

```python
import pormake as pm
from pormake.nets.connectivity import expand
from pormake.nets.expanded_net import coordination_sequences
from pormake.nets.net import NetDescription, NetEdge, NetNode

net = NetDescription(
    name="my-pcu",
    space_group="Pm-3m",
    cell=(1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
    nodes=(
        NetNode(
            label="V1",
            coordination_number=6,
            position=(0.0, 0.0, 0.0),
            coordination_sequence=(6, 18, 38, 66, 102),
        ),
    ),
    edges=(
        NetEdge(
            center=(0.0, 0.0, 0.5),
            endpoints=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ),
    ),
    source="written by hand",
)
print(pm.Topology.from_net(net))
print(coordination_sequences(expand(net), 5))
```

```text
Topology my-pcu, (6)-cn, num edge types: 1
[[  6  18  38  66 102]]
```

A wrong description does not get through. With 103 instead of 102 in the last
shell, `Topology.from_net` raises
`NetConnectivityError: net my-pcu (written by hand): the coordination sequences do not match`.

## How to add or correct a bundled net

Most nets need no file, because RCSR provides them. Add a file only if the net must
work offline or its slot numbers must be fixed.

1. Write `src/pormake/database/topologies/<symbol>.cgd`. List `EDGE` entries with
   both ends, so that nothing has to be inferred.
2. Add its TD10 to `tests/data/td10.txt`. Take the value from RCSR, never from
   PORMAKE.
3. Run `src/pormake/nets/tests/test_topology_samples.py`.
4. If you change an existing file, compare the slots before and after. Changed slot
   numbers belong at the top of the changelog.

## How to add a building block

1. Put the `.xyz` file in `src/pormake/database/bbs/`, or in `periodic_bbs/` for a rod
   or sheet. Use `N<number>` for nodes and `E<number>` for linkers. For a rod or sheet, run
   `.github/scripts/add_periodic_blocks.py` afterwards, which writes the index.
2. Write the bond list with the real [bond types](#bond-types). Guessed bonds
   are all single. With the pairs and `X` atoms in place, run
   `make data-bonds ARGS="src/pormake/database/bbs/E14.xyz"` with the path
   of the new file. Compare the proposals with the crystal. Add `--write`
   inside the quotes to change only the type column. Check the file again.
3. Put every `X` where the missing bond goes, see
   [above](#building-block-files). For a rod or sheet, `cut_blocks` in `src/pormake/blocks/periodic_block.py` makes the
   block from a crystal structure. Name the crystal and its licence in `source=`.
4. Compare it with the nodes it should fit:
   `Locator().calculate_rmsd(topology.unique_local_structures[0], block)`.
5. Run `src/pormake/blocks/tests/test_block_data.py`, which checks the bonds, their lengths and the
   place of every `X`. It counts the bundled blocks, so raise the number there. Run
   `src/pormake/database/tests/test_repaired_blocks.py` as well: it finds carbon atoms and
   oxygen atoms on metals that lack hydrogen.

# Real crystals with known answers

35 framework crystals from the Crystallography Open Database (COD, public domain)
with answers that were collected from the literature and by counting, without any
code of PORMAKE. They judge the decomposer; nothing here may be corrected to agree
with it.

| File | Content |
|---|---|
| `<name>.cif` | The crystal as published, with disorder, solvent and partial occupancies |
| `answers.json` | What is known about each crystal, with sources |
| `check_answers.py` | Counts nodes, linkers and nets again with ASE and distances |

From the CIF files only bulky items were removed: reflection lists, embedded SHELX
files (`hkl`, `res`, `fab`), powder patterns, and the tables of angles, torsions and
hydrogen bonds. Cell, symmetry, sites, occupancies, disorder groups and bond tables
are untouched. The original is `https://www.crystallography.net/cod/<cod_id>.cif`.

## Fields of `answers.json`

A missing field means that the answer is not known. It never means "none".

| Field | Meaning |
|---|---|
| `cod_id`, `name`, `reference` | COD number, usual name, DOI of the paper of this crystal |
| `formula_unit` | Formula of the framework, with source |
| `building_units` | `cluster` (also single metal atoms), `rod`, `organic` |
| `framework_periodicity` | 3, or 2 for a layered framework |
| `net` | One entry per convention: RCSR symbol and sources |
| `interpenetrating_nets` | Number of separate nets |
| `nodes`, `linkers` | Written by hand from the published formula: idealised composition, connections, number per cell |
| `coordinated_solvent`, `terminal_ligands` | What hangs on the metal atoms and connects nothing |
| `guests`, `counter_ions` | Free molecules and ions, and those the paper has but the file lacks |
| `disorder`, `hydrogen` | Kind of disorder; which hydrogen atoms are missing |
| `metal_in_linker`, `chirality`, `file_notes` | Where they apply |
| `disputed` | Where sources disagree, or where a name depends on the convention |
| `recipe` | What the checker has to be told, see below |
| `counted` | Output of the checker, compositions weighted with the occupancies |

"This paper" in a source is the paper under `reference`. "Counted from the CIF" is
what `check_answers.py` does.

### Conventions in `net`

| Key | Vertices |
|---|---|
| `single-node` | Every cluster and every linker with three or more ends |
| `all-node` | Branch points inside a linker are vertices of their own |
| `points-of-extension` | The carbon atoms of the carboxylates (or the azolate rings); the only choice for rods. CrystalNets calls it PE |
| `crystalnets-standard` | "Standard" of CrystalNets.jl |
| other text | As it says |

For a rod, `connections` counts linker ends per repeat of the rod in the cell, and
`composition` is the metal content of that repeat.

## The checker

    python tests/data/crystals/check_answers.py
    python tests/data/crystals/check_answers.py --describe HKUST-1

It expands the sites with the symmetry operations, joins atoms closer than the sum
of the covalent radii plus 0.3 Å, groups metal atoms closer than `metal_distance`,
and calls every remaining piece that touches two or more groups a linker. It checks

* the hand-written `nodes`, `linkers`, number of nets and periodicity,
* the metal atoms per cell against formula and Z of the file,
* the number of vertices within ten steps (TD10) against `../td10.txt` for the
  `single-node` name of a three-periodic net without rods,
* the stored `counted`, which only guards against changes.

Limits: TD10 is an invariant, not a proof. pcu shares it with smd, sni, sxd and tfs,
rho with lta, tbo with bor and maw. Nets of rods are not checked by the script; they
come from print only. Occupancies are added up, so two positions of one linker count
as one linker.

`recipe`: `metal_distance` (Å), `slack` (Å, instead of 0.3), `leave_out` (labels of
second positions that would join two units), `linker_metal` (metal atoms inside a
linker), `node_ligands` (ligands that belong to the node), `metal_carbon_bonds`
(cyanides), `cut` and `node_atom` (frameworks without metal).

## Not in the COD, or not found there

PCN-222 and MOF-545 (NU-1000 has the same net, csq), MOF-14 (DUT-64 has its net, pto,
as a single copy), IRMOF-9, DUT-49 itself (DUT-148 is an analogue), ZIF-4 itself
(qtz-Zn-mIm2 is the second imidazolate). MIL-101 is in the COD
(4000663), but its file gives the formula as C H Cr O; MIL-100 is here instead.

# Keep the space groups in a table instead of asking pymatgen

| | |
| --- | --- |
| Number | 0008 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-25 |
| Decider | The owner of the project |
| Source | Changelog of 0.3, "Removed"; issue #36 |

## Context

PORMAKE used two things of pymatgen: the symmetry operations of a space group, and the
lattice vectors that belong to six cell parameters. pymatgen brings pandas, plotly, sympy and
many others with it. They conflicted with other packages of users (#36), and a web page that
runs PORMAKE has to load them all.

The order in which pymatgen returns the operations is the order of the slots, which users
write into their scripts. It follows from no rule of crystallography: pymatgen puts the
operations into a Python `set`, and the order is the one in which this set gives them back.

## Decision

`src/pormake/database/space_groups.txt` lists the operations of every symbol and setting that
pymatgen knows, in its order. `src/pormake/space_groups.py` looks them up. The lattice vectors
are a formula of a few lines in `src/pormake/connectivity.py`. pymatgen is no longer a
dependency.

## Trade-off

**For:** A new environment has 17 packages instead of 41. The order of the slots
is written down and cannot change with a version of pymatgen or Python.

**Against:** The package holds 170 kB of text, 23 kB when compressed. A mistake in it would be
ours to correct. The tests compare all 530 settings of spglib with it.

## Alternatives

| Alternative | Why not |
| --- | --- |
| spglib at run time | It does not exist for web browsers, and returns another order |
| ASE, which is needed anyway | It returns another order, and does not know all symbols |
| A generator from Hall symbols | It is shorter, but needs the same list of symbols and a copy of how a Python `set` orders its members. Nobody could check that by reading it |
| Only the settings that RCSR uses | Files of users with other settings would no longer load |

## Consequences

- All 2404 bundled nets and all nets of RCSR are the same as before, to the last bit.
- `tests/data/slot_hashes.txt` pins the slots of all bundled nets.
- The tests still use pymatgen, to read CIF files with another program.

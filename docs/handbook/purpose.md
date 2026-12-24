# Purpose and scope

> **At a glance**
>
> PORMAKE takes a net and molecular building blocks and returns a periodic
> framework with atoms, bonds and a unit cell. It works with geometry only. It
> does not compute energies.

## What PORMAKE does

A user chooses a net, such as `tbo`, and one building block for each kind of
node and edge. PORMAKE scales the net to the size of the blocks, places the
blocks on it, joins them, and returns a `Framework` that can be written as a CIF
file. The typical results are metal-organic frameworks (MOFs) and covalent
organic frameworks (COFs).

The project serves two kinds of use:

- **Scripts that build many structures.** They call the Python API, often for
  thousands of combinations. For them, slot numbers, argument names and results
  must stay the same from one release to the next.
- **People who build one structure.** They use the README examples, the
  `pormake` command or the local web page.

The Python API is the primary interface. The command and the web page only pass
the choices of the user to it.

## What is out of scope

- **Energies.** There is no force field, no charge calculation and no relaxation
  of the atoms. Blocks are rigid. Relax the result with another program before
  you compute properties from it.
- **Judging stability.** PORMAKE reports how well blocks fit (`max_rmsd`,
  `relax_obj`, `max_twist`), not whether a material can be made.
- **Hosting.** The web page has no login. It is meant for the computer it runs
  on.
- **Inventing nets.** Nets come from RCSR or from files of the user.

## Sources of truth

When two places say different things, the one in this table is right.

| Fact | Source of truth | Everything else |
| --- | --- | --- |
| Which net a symbol stands for | RCSR | The bundled `.cgd` files, checked against `tests/data/td10.txt` |
| Which nodes an edge joins | The symmetry of the net, proved with coordination numbers and sequences | Distances, used only to propose edges that a source leaves out |
| Slot numbers of a net | The order in `Topology`, pinned by `tests/data/slots.json` | `describe()` and the examples |
| The space group of a net description | The file it came from | `atoms.info["spacegroup"]` |
| Which atoms are bonded in a result | `Framework.bonds` | Bonds that another program guesses from distances |
| Public names and arguments | `src/pormake/__init__.py` and the docstrings | README, web page |
| Version number | `pyproject.toml` | The git tag, checked by `.github/workflows/release.yml` |
| What changed for users | [CHANGELOG.md](../../CHANGELOG.md) | Release notes on GitHub, copied from it |

## Known limits

These are limits of the current code, not mistakes in it. Plans to remove some
of them are in the [roadmap](../../ROADMAP.md).

| Limit | What a user sees | Where |
| --- | --- | --- |
| The scaler moves nodes and cell freely and does not keep the symmetry of the net | HKUST-1 comes out with cell angles of 90.4, 90.0 and 89.8 degrees instead of 90 | `src/pormake/scaler.py` |
| Layers and rods of a net have no spacing term | The cell length across a layer is arbitrary; the user sets it | `src/pormake/scaler.py` |
| The choice of node orientations is a heuristic search | The result is reproducible and replaces the first fit only when it is better, but it may not be the best one | `src/pormake/orientation.py` |
| A better arrangement may need a larger cell | A warning names the supercell; it is not used automatically, and only doubled cells are tried | `src/pormake/orientation.py` |
| A node block may be replaced by its mirror image when only that image fits its slot | A chiral node can appear with the other hand | `Builder._match_nodes` in `src/pormake/builder.py` |
| All rods in one build are parallel, and finite nodes cannot be mixed with rods or sheets | `PeriodicBuildError` | `src/pormake/periodic_builder.py` |
| Building blocks are rigid | Flexible frameworks such as MIL-53 get the ideal angles of their blocks | `src/pormake/periodic_builder.py` |
| The command and the web page build from finite blocks only | Rods and sheets need Python | `src/pormake/cli.py`, `src/pormake/web/` |
| Nine RCSR records contradict themselves and are refused: `kpc-a`, `qyc`, `laf`, `cmi-c*`, `cmt`, `qcb`, `qbe-z`, `qca`, `qqs` | `NetConnectivityError` with the reason (RCSR data of 2026-12-24) | `src/pormake/connectivity.py` |
| Windows is not tested | It may work; nobody checks it | `.github/workflows/test.yaml` |
| The decomposer is experimental | Its functions may change in any release | `src/pormake/experimental/decomposer/` |

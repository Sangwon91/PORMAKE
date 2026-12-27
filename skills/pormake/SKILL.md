---
name: pormake
description: Build crystal structures of MOFs, COFs, ZIFs, zeolites and other reticular frameworks with the Python library PORMAKE, from a net and molecular building blocks. Use when someone wants the structure (CIF) of a known or hypothetical framework, wants to replace a linker or metal cluster, use a custom molecule as a linker, stack COF layers, interpenetrate nets, make missing-linker or missing-cluster defects, build rod or sheet MOFs such as MOF-74 and MIL-53, enumerate many candidate frameworks, or take a crystal apart into net and blocks.
---

# PORMAKE

PORMAKE puts building blocks on the nodes and edges of a net and works out the cell. It computes geometry only, not energy.

## What goes wrong without care

- **It builds what you ask for, including chemical nonsense.** None of the numbers that it returns checks the chemistry. You decide which atoms may be bonded.
- **Block names are numbers.** `N16` and `E11` say nothing, and a wrong guess builds without an error. Look a block up before you use it, with `scripts/find_blocks.py` or [references/blocks.md](references/blocks.md).
- **Carboxylates belong to the metal block.** The linker of a carboxylate MOF is what is left when both COOH groups are taken off: terephthalic acid is `E14`, a plain benzene ring.
- **The interface has changed a lot.** What you remember about PORMAKE may be from an older version. Check `help(...)` on the installed version when a call fails, and do not write a substitute by hand.

## Setup

Python 3.12 or newer. In a [uv](https://docs.astral.sh/uv/) project whose `requires-python` is `>=3.12` or later (`uv init --python 3.12` creates one), run `uv add pormake`, and run every script in this skill with `uv run`. Otherwise, run `pip install pormake`. Check first that the version has what this skill uses:

```sh
python -c "import pormake as pm; print(hasattr(pm, 'rank_nets'))"
```

`False` means an older release, 0.2 or earlier. It has only `Builder`, `Database`, `Locator` and `BuildingBlock`. Tell the user what is missing, and ask before you install a development version.

## Steps

1. **Name the chemistry.** Write down the metal unit, the organic parts and how they are joined. For a known material find out its net. If the net is unknown, rank candidate nets in step 4. If the request does not specify a choice that affects the structure (such as linker isomer, degree of interpenetration, or stacking), choose the usual case and say so.
2. **Find the blocks.** The scripts are in the folder of this skill.

   ```sh
   python scripts/find_blocks.py --arms 4 --has Cu      # nodes with four connection points and copper
   python scripts/find_blocks.py --formula C10H6        # five naphthalenes and an azulene: same formula
   python scripts/find_blocks.py --show E11             # atoms, bonds and the places where it is joined
   ```

   No block fits? Make one from the user's molecule, see [references/special-cases.md](references/special-cases.md).
3. **Check what will be bonded.** Clusters with carboxylates end in carbon and need a linker that ends in carbon. The pyridines and azolates (`E_pyrazine`, `E_bipyridine`, `E_2-methylimidazolate` and others in [references/blocks.md](references/blocks.md)) belong on metal atoms: single ones such as `N_octahedral_Zn`, or, for pyridines, the sheet `Zn2-bdc2`. PORMAKE warns when carbon is bonded to a metal atom. Take that seriously. Look at any other block with `--show` before you put it on a metal.
4. **Build.**

   ```python
   import pormake as pm

   database = pm.Database()
   framework = pm.Builder().build_by_type(
       topology=database.get_topo("tbo"),
       node_bbs={0: database.get_bb("N10"), 1: database.get_bb("N409")},
       edge_bbs={(0, 1): None},  # None: the two nodes are bonded directly
   )
   framework.write_cif("HKUST-1.cif")
   ```

   A node type takes a block with as many connection points as `topology.unique_cn` specifies. An edge type is named by its two node types, the smaller first. `topology.describe()` lists both. If you do not know the net, let PORMAKE compare the shapes. This takes seconds to five minutes:

   ```python
   fits = pm.rank_nets([database.get_bb("N10"), database.get_bb("N409")])  # a linker is the second argument
   for fit in fits[:5]:
       print(fit.name, fit.strain, fit.contact)
   best = fits[0]
   framework = pm.Builder().build_by_type(best.topology, best.nodes, best.edges)
   ```

   `fit.strain` and `fit.contact` are the `strain` and `min_contact` of step 5. `fit.rmsd` says how far the connection points deviate from the directions of the edges, and it is the only number for the nets further down, which were not built. Several nets often fit equally well, and the one that forms depends on the synthesis. Among equally good nets, prefer that of a known material with the same metal unit and a similar acid, then the one with the fewest types of nodes. Tell the user the others. `database.find_topologies([3, 4])` immediately lists all nets whose nodes have these numbers of connection points.

   For one rod or sheet, use the same search with the block itself and an optional linker. Build the result with `pm.PeriodicBuilder()`. See [Rods and sheets](references/special-cases.md#rods-and-sheets).
5. **Check the result**, every time and for each structure of a set. `pm.find_doubts(framework)` says in words what is suspicious, for example which two atoms are closest and whether this can be a hydrogen bond. An empty list means that nothing was found, not that the structure is right, so read the numbers as well:

   | `framework.info[...]` | Good | If not |
   | --- | --- | --- |
   | `max_rmsd` | up to 0.3 | The block has the wrong shape for its node. Take another net or block |
   | `max_joint_length` | about 1.5 Å for C-C, 1.9 to 2.3 Å for N on a metal atom of the first row | The blocks do not reach each other |
   | `min_contact` | 0.75 or higher | Atoms overlap. Take a longer linker or another net |
   | `strain` | below 1. MOF-5 has 0.0, HKUST-1 0.4 and UiO-66 0.6 | Bonds between blocks are bent or stretched. Other orientations, mirror images and doubled cells were tried already. Take another net or block. `find_doubts` warns only from 4 upwards |
   | `max_twist` | up to 30°, either way | Adjacent planar groups are twisted away from the angle that they prefer. Another net may suit them better |
   | `max_bend` | up to 10° | Only from `PeriodicBuilder`: the linker does not suit the rod or sheet (`PeriodicBuilder` accepts up to 30°) |
   | `max_gap` | near 0 Å | Only from `PeriodicBuilder`: the blocks do not reach each other |

   `PeriodicBuilder` gives no `strain`, and its `max_rmsd` is a gap in Å and says nothing about shape. For a known material, compare the cell with the measured one.
6. **Report.** Report the file, the net, what each block is and not only its number, the cell, the numbers of step 5, and what you chose yourself. Say that the structure is not relaxed and has to be relaxed before anybody computes properties. PORMAKE does not predict whether the material can be made or is stable, so do not claim it.

## Special cases

Read the part of [references/special-cases.md](references/special-cases.md) that you need before you write code for it:

| Task | Part |
| --- | --- |
| A custom molecule as a linker or node | Custom blocks |
| Missing linkers or clusters | Defects |
| 2D COFs, stacking | Layers |
| Two or more nets in one crystal | Interpenetration |
| MOF-74, MIL-53, pillared layers, other infinite metal units | Rods and sheets |
| ZIFs, zeolites, bent linkers | Bent linkers |
| Several linkers or metals in one crystal | Mixed blocks |
| Net and blocks of a CIF file, or replacing a block in it | Crystals |
| Hundreds of structures | Many structures |

Do not cut, move or delete atoms in a finished CIF file to get one of these. PORMAKE keeps bonds and open ends right, and an edit by hand does not.

## Credit

Publications that use PORMAKE cite Lee et al., ACS Appl. Mater. Interfaces 2021, 13, 23647, https://doi.org/10.1021/acsami.1c02471. Rods and sheets named `R` or `S` with a number are from CoRE MOF 2019, https://doi.org/10.5281/zenodo.3370144, CC BY 4.0. Name this source when a structure contains one.

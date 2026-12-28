# Special cases

Every part assumes:

```python
import pormake as pm

database = pm.Database()
builder = pm.Builder()
```

## Custom blocks

A block is an XYZ file with an `X` for each place where the molecule is joined. Three steps make one from a whole molecule:

1. Take off what the molecule loses when it binds. For a carboxylate MOF this is the whole COOH group, with its carbon atom, because the metal block has it. An imidazole or a pyridine loses at most the hydrogen on nitrogen.
2. Put an `X` where each of these groups was: on the line to the atom that is gone. Two blocks that meet each contribute a part of the new bond, so the distance is the bond length minus the part of the other block. That is 0.75 Å from carbon that will be bonded to carbon. For single metal atoms (`N_tetrahedral_Zn` and others), which contribute their whole radius, it is 0.71 Å from nitrogen and 0.66 Å from oxygen. Half of the metal-N bond length would be wrong there. Compare `max_joint_length` with the usual distance.
3. List the bonds, with indices from 0 and the types `S`, `D`, `T` or `A` (aromatic).

```python
import ase

linker = pm.BuildingBlock.from_atoms(
    ase.Atoms(symbols, positions),  # with the X atoms
    "my-linker",
    bonds=[(0, 1), (0, 2), (1, 3)],
    bond_types=["T", "S", "S"],
)
linker.write("my-linker.xyz")  # pm.BuildingBlock("my-linker.xyz") reads it again
```

Two `X` atoms make a linker, and three or more make a node. Then count: the formula of the block plus what was taken off has to be the formula of the molecule.

A node whose rings are all tilted in one direction, like the blades of a propeller, is chiral. PORMAKE uses its mirror image as well where that fits better, and `info["mirrored"]` lists the slots. It preserves the handedness of a block with a stereocenter. It does not detect axial chirality, as in binaphthyl: pass `mirror=False` to keep one enantiomer.

For several bonds to one neighbor, use one `X` at the mean of their midpoints.
List every bond to that `X`, with `joint_bonds=True` in `from_atoms` or
`pormake=joint-bonds` in the XYZ comment. Check `block.holders` for the atoms at each connection point. If one side has a single atom, it is bonded to all atoms of the other side. Otherwise both sides must have the same number of bonds. Rods and sheets need separate connection points.

## Defects

`remove_linkers` and `remove_nodes` leave blocks out and close open ends with hydrogen. That suits blocks that end in carbon. Where a metal atom is left open, hydrogen makes a metal hydride (Zn-H in ZIF-8 or at a missing pillar): `metal_cap=database.get_bb("C_water")` puts water there and leaves the other ends to `cap`. Any block with one `X` works, including as `cap`: a methyl group as the cap turns the carboxylate that is left into an acetate instead of a formate. Repeat the net first, so that there are enough slots for a percentage. The number is rounded to whole blocks.

```python
net = database.get_topo("fcu") * 2  # eight cells
blocks = builder.make_bbs_by_type(
    net, {0: database.get_bb("N419")}, {(0, 0): database.get_bb("E14")}
)
places = pm.draw_linkers(net, {(0, 0): "10%"}, seed=1)
framework = builder.build(net, pm.remove_linkers(net, blocks, places))
```

`remove_nodes(net, blocks, slots)` takes numbers from `net.node_indices` or from `pm.draw_nodes(net, blocks, {0: "10%"}, seed=1)`, and the linkers around a node go with it. A removed linker leaves its carboxylates behind as formate, since they belong to the metal block. Defects in rods and sheets work in the same way: `sql * (2, 1, 3)` has two rods next to each other with three periods each, and a rod is always taken out as a whole. Report the seed and how many blocks are missing.

A finished framework, such as a crystal from `pm.decompose` or a stack of layers, does not have to be built again. Use the names of the blocks, or of the units of the crystal (`linker1`):

```python
large = pm.make_supercell(pm.decompose("known.cif").build(), (2, 1, 1))
places = pm.draw_blocks(large, {"linker1": "10%"}, seed=1)
framework = pm.remove_blocks(large, places)
```

## Layers

Build the sheet on a flat net (`hcb`, `sql`, `kgm`, `hxl`), then stack it.

```python
layer = builder.build_by_type(
    database.get_topo("hcb"), {0: database.get_bb("N19")}, {(0, 0): database.get_bb("E14")}
)
framework = pm.stack_layers(layer, "eclipsed")
```

The names are `eclipsed` (AA), `inclined` (slipped), `serrated` (zigzag), `staggered` (AB) and `abc` (ABC). `gap=3.4` in `build_by_type` sets the free distance between sheets. PORMAKE does not know which stacking a material takes, so say which one you chose. 2D nets are downloaded on first use.

## Interpenetration

```python
most = pm.max_interpenetration(framework)
print(most.copies, most.inverted)  # maximum number of interpenetrating nets that fit, and whether every second one must be inverted
double = pm.interpenetrate(framework, 2, inverted=most.inverted)
```

The first call tries inverted copies only if shifted ones do not fit. A `ValueError` says that this number of nets was not found to fit. Only shifted or inverted copies are tried. Nets that interpenetrate in other ways, as in MOF-14, can exist although nothing was found. Enough space does not prove either that the crystal is interpenetrated, so tell the user which form you built and that the other is possible.

## Rods and sheets

To find a net for one rod or sheet, use the same search as for finite blocks. Leave out the linker for direct bonds.

```python
fits = pm.rank_nets(database.get_bb("Zn-MOF-74"), database.get_bb("dobdc-ring"))
if fits:
    best = fits[0]
    framework = pm.PeriodicBuilder().build_by_type(best.topology, best.nodes, best.edges)
    print(best.name, best.strain, pm.find_doubts(framework))
```

The search tries up to three 2D nets from RCSR with one node type, or a stack for a sheet. A sheet needs no download. Increase `n_built` to try more layers. Check the doubts even when the strain per junction is low. For mixed nodes, choose the net yourself.

In MOF-74 and MIL-53 the metal atoms form infinite chains. No finite node can represent one. `PeriodicBuilder` places a rod on the node of the 2D net seen along the rod axis, and a sheet on `pm.stack()`. Ordinary blocks can take the other nodes of such a net. On a 3D net, such as `etb` for MOF-74, a rod takes the nodes and the edges that it runs along: `help(pm.find_strands)`.

```python
for entry in pm.find_periodic_blocks(kind="rod", metals="Fe", linker="E14"):
    print(entry.name, entry.formula, entry.combinations, entry.refcode, entry.doi)

framework = pm.PeriodicBuilder().build_by_type(
    database.get_topo("sql"),  # the net of a combination
    {0: database.get_bb("R52")},
    {(0, 0): database.get_bb("E19")},
)
```

`metals`, `linker`, `net` and `n_connection_points` narrow the list, which starts with the most common ones. `entry.combinations` has the pairs of net and linker that were built without doubts; with `net` or `linker`, blocks that have such a pair come first. `entry.nets` and `entry.linkers` are those of the known crystals, where a second linker may be necessary. Other linkers that end in the same atoms often fit as well. Solvent molecules were removed from these crystals, including from metal atoms. Hydrogen on bridging oxygen is missing in some of them. `entry.hydrogen_note` names the complete rod where one is known: `R11` is an iron rod of MIL-53 that lacks the OH hydrogens of `R52`. Where the note is empty, compare `entry.formula` with the known one. Units with a known name are `Zn-MOF-74` with `dobdc-ring` on `hcb`, `Al-MIL-53` with `E14` on `sql`, and the sheet `Zn2-bdc2` with the pillar `dabco` on `pm.stack()`, which is called `stack` in `entry.nets`. A search that finds nothing can run for more than a minute; `seconds=20` ends it with a `PeriodicBuildError`. `build_all(net, blocks)`, with `blocks = pm.Builder().make_bbs_by_type(net, nodes, edges)`, returns all arrangements that were found, the best first.

If neighboring rods have to be oriented differently, the framework has 2 or 4 cells of the net, which `info["supercell"]` reports. `max_enlarged_atoms=0` keeps one cell. A `max_bend` above 10° after that means that the linker does not suit the rod.

Pillars such as `dabco` and `E_bipyridine` stand on the zinc atoms of `Zn2-bdc2`. For a pillar with pyridine ends that is not in the package, take the sheet `Zn2-bdc2-py2`, which has the rings already, and only the part between them as the linker.

## Bent linkers

Imidazolates (`E_2-methylimidazolate` and others) and oxygen (`E_oxide`) join tetrahedral atoms such as `N_tetrahedral_Zn` and `N_tetrahedral_Si` on nets such as `sod`, `rho`, `dia` and `fau`. Leave `settle` at its default, because it relaxes the bent bonds. ZIF-8 is `sod` with `N_tetrahedral_Zn` and `E_2-methylimidazolate`.

## Mixed blocks

`make_bbs_by_type` returns a list with one block for each slot of the net. Change entries, then build from the list.

```python
net = database.get_topo("pcu") * 2
blocks = builder.make_bbs_by_type(
    net, {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E14")}
)
for slot in net.edge_indices[::4]:
    blocks[slot] = database.get_bb("E72")  # aminobenzene
framework = builder.build(net, blocks)
```

Linkers of different length strain the structure. For an ordered arrangement of two metals or linkers, `pm.lower_symmetry` splits a node or edge type.

## Crystals

```python
parts = pm.decompose("known.cif")
print(parts.summary(), parts.warnings)
print(parts.verify().is_reproduced)  # built again from its parts and compared
new = parts.replace({"E14": database.get_bb("E34")}).build()
```

Choose `convention` for the cuts. For finite units, count neighboring units and not bonds, even when two carboxylates hold the same cluster. Use `unit.block` for replacements. A bundled block named by `unit.known_as` may have separate connection points for those bonds.

To build a new framework by type, use `choice = parts.net.blocks_by_type`
and pass `choice.topology, choice.node_bbs, choice.edge_bbs` to
`build_by_type`. Use `PeriodicBuilder` if `parts.net.has_rods`, otherwise
`Builder`. When `choice.is_own` is true, keep the supplied topology even if
the graph has a known name. Check `choice.nodes` for two-connected linkers
and `choice.edges` for negative class keys before replacing a block.

Keep the XYZ comment when saving or exchanging blocks. It records which
atoms were bonded at each point. The builder can use either side of a cut
to choose among orientations with similar fits. Check `pm.find_doubts(framework)`
for changes of partner element, which can be deliberate. Copies of one unit
can differ in the crystal. The counts cannot tell cis and trans positions
around a single atom apart. To keep every original bond, use `parts.build()`.

`parts.rank_blocks("linker1")` finds the blocks that suit the place of a unit, the best first: `fits[0].block` goes into `replace`. It builds 20 of them, which takes seconds. Look at `fit.is_sound`, `fit.doubts` and `fit.refusal`, and at `fit.has_same_ends`: it is false if the block binds with other elements. Charges are not compared.

`build` changes the crystal itself: all interpenetrating nets and layers are there, and unchanged units keep their positions and orientations. `build(framework=0)` gives one net alone, `build(net="ideal")` the regular geometry of the net, drawn from its connections alone if it has no known name (`parts.net.is_drawn`). `new.info["units"]` names the crystal unit corresponding to each slot.

In phosphates and dense oxides every metal atom is a unit, and a warning says so. Such a framework is rigid: replace a ligand only with one of about the same size. If `build` returns overlapping atoms, check whether the crystal already had them (`new.info["crystal_contact"]`).

`solvent="remove"`, `hydrogen="add"` (on carbon only) and `hydrogen_bonds=True` help with files from databases. If a file can be read in several ways, the error names the options.

## Many structures

Loop, and keep a structure only if `info` passes all limits of step 5 in the skill, `max_bend` included for rods and sheets. `pm.log.disable_print()` turns off progress messages. Use several processes with one `Database` each and set `OPENBLAS_NUM_THREADS=1`. Report how many were tried, kept and dropped, and why.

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
- **People who build one structure.** They use the examples, the `pormake` command or
  the local web page.

The Python API is the primary interface. The command and the web page only pass
the choices of the user to it.

## Why each part exists

The idea of PORMAKE fits in one sentence and has not changed since the first version:

> Choose a net and a few building blocks, and get the crystal.

Every other part was made because this sentence did not hold for somebody. They got stuck
at one of six questions:

| | Question | Where it failed in version 0.2 | What answers it now |
| --- | --- | --- | --- |
| 1 | Can I trust the structure? | UiO-66 is cubic, but its cell came out with edges of 19.86, 21.33 and 21.11 Å | 653 corrected blocks. Linkers and nodes rotate to fit their neighbors, and all blocks settle together with the cell. `strain` and `find_doubts` say what is wrong. The cell of UiO-66 is now 20.72 Å long, compared with 20.75 Å in the crystal |
| 2 | Can my material be built? | The infinite rods of MOF-74, the bent linkers of ZIFs and the layers of COFs had no place on a net | Rods and sheets, 2D nets, bent linkers, single-atom nodes, hydrogen-bonded pairs |
| 3 | Which net and which blocks? | A paddlewheel was called `N409`, and anyone who did not know the net had to guess it | Finding the nets that fit given blocks and the blocks that fit a net, and every net of RCSR by name |
| 4 | What if the crystal is not perfect? | Linkers could be mixed, but where one was left out, a direct bond joined its two clusters. Nothing built interpenetrating nets or shifted layers | Missing linkers and clusters with capped ends, interpenetration, stacking of layers, separate types for sites that the net makes equivalent |
| 5 | Can I start from a crystal? | Blocks could be cut from a crystal, but nothing checked whether they were right | `decompose` takes a crystal apart, checks the parts by rebuilding it, and replaces them |
| 6 | Can I work without a script, or with thousands of structures? | There was only Python, and an update could break a script | A command, a web page, a skill for AI agents, tables that compare many structures, and names that stay the same in all versions 1.x |

The answers to question 1 apply without being asked for: a script for version 0.2 gets them. Those
to the other questions are opt-in, so the basic case is still a net, its blocks and one call. Keep
it so: a new option must have a default that lets users ignore it.

[What PORMAKE can do](../features.md) lists all functions under these six questions.
A new function that answers none of them does not belong here.

## What is out of scope

- **Energies.** There is no force field, no charge calculation and no relaxation of the
  atoms. Blocks are moved and turned as a whole, but stay rigid. Relax the result with
  another program before you compute properties from it.
- **Judging stability.** PORMAKE reports how well blocks fit (`max_rmsd`,
  `relax_obj`, `max_joint_length`, `max_twist`, `strain`), not whether a material can be made.
- **Hosting.** The web page has no login. It is meant for the computer it runs
  on.
- **Inventing nets.** Nets come from RCSR or from files of the user.

## Sources of truth

When two places say different things, the one in this table is right.

| Fact | Source of truth | Everything else |
| --- | --- | --- |
| Which net a symbol stands for | RCSR | The bundled `.cgd` files, checked against `tests/data/td10.txt` |
| Which nodes an edge joins | The symmetry of the net, checked against the coordination numbers, the coordination sequences and the number of interpenetrating nets that the source gives | Distances, used only to propose edges that a source leaves out |
| Slot numbers of a net | The order in `Topology`, which follows that of the operations in `src/pormake/nets/space_groups.txt`; pinned by `src/pormake/nets/tests/data/slots.json` and `src/pormake/nets/tests/data/slot_hashes.txt` | `describe()` and the examples |
| The space group of a net description | The file it came from | `atoms.info["spacegroup"]` |
| Which atoms are bonded in a result | `Framework.bonds` | Bonds that another program guesses from distances |
| Public names and arguments | `src/pormake/__init__.py` and the docstrings; pinned by `tests/data/interface.json` and `tests/data/block_names.txt` | README, examples, web page |
| Version number | `pyproject.toml` | The git tag, checked by `.github/workflows/release.yml` |
| Why a part exists | The six questions [above](#why-each-part-exists) | README, [features.md](../features.md), and every other text about PORMAKE |
| Which functions there are, and where each is explained | [features.md](../features.md), compared with the code by `tests/test_features.py` | The table of contents of any other text |
| What changed for users | [CHANGELOG.md](../../CHANGELOG.md) | Release notes on GitHub, copied from it |

## Known limits

These are limits of the current code, not mistakes in it. Plans to remove some
of them are in the [roadmap](../../ROADMAP.md).

| Limit | What a user sees | Where |
| --- | --- | --- |
| The scaler moves nodes and cell freely and does not keep the symmetry of the net. Only settling restores it | Without settling, HKUST-1 with a paddlewheel that is not an exact square has cell angles between 90.3 and 91.2 degrees instead of 90 | `src/pormake/assembly/scaler.py` |
| Three hydrogen atoms have no twofold axis, so a methyl group on one lowers the symmetry. In the crystal it is disordered there | Zinc 2-methylimidazolate on `dia` is Fdd2, and I-42d without the hydrogen atoms of its methyl groups | `src/pormake/assembly/methyl_symmetry.py` |
| How a methyl group is drawn in a block makes no difference for its hydrogen atoms, but the atoms around it can still depend on it: during the build, the groups rotate from the orientation in which they are drawn | With the groups drawn at other angles, the other atoms of 35 out of 49 frameworks ended up at different positions, in some by less than 0.01 ångström. The strain of `lvt` with `N34` went from 3.3 to 2.0. ZIF-8 stayed the same. Beginning every build with groups at one angle ends this, but the angles of the bundled blocks come from crystals, and without them `nbo` with `N267` lost its symmetry and its strain went from 4.3 to 6.8 or more | `src/pormake/assembly/methyl.py` |
| Most blocks from crystals are not exactly symmetric, so structures built from them do not have the full symmetry of the net | The space group is lower than that of the material, or spglib needs a tolerance of a few tenths of an ångström. `symmetrize=True` in `Builder.build` makes the blocks exactly symmetric, which gives more symmetry but not less strain | `src/pormake/blocks/block_symmetry.py` |
| Some nets have several shapes without any strain, because blocks can rotate together. PORMAKE takes one of them | The crystal may have another one, so the cell can be wrong although `info["strain"]` is 0. This is so for ZIF-4 on `cag` and Zn(mIm)₂ on `qtz`. Zinc imidazolate on `zni` has a soft cell and is up to 2 % off | `src/pormake/assembly/settling.py` |
| Guests, other nets and charges are not known when blocks settle | One of the interpenetrating nets of COF-300, built alone, is 15 % too long along *c*. The tetrahedra of ZIF-65 are flattened in the crystal, and its cell comes out 1.9 % too small | `src/pormake/assembly/settling.py` |
| Nothing settles with `optimize_orientation=False`, a custom locator, a custom scaler or a block with open ends. Rods and sheets have a refinement of their own | `info["settled"]` is `False`. With open ends, `info["strain"]` is `nan`. Caps and vacancies from `cap_ends` and `vacancy` are no such blocks, so structures with them settle | `Builder.build` in `src/pormake/assembly/builder.py`, `src/pormake/assembly/settled_draft.py` |
| The structure of some nets depends on how a source describes them: which lattice vectors it names and in which order it lists the nodes | [Several arrangements can be equally good](numerics.md#names-of-the-lattice-vectors). Of 24 structures on well known nets, 20 were the same for four descriptions, and of 28 with random nodes and symmetric linkers, 19 were. If the blocks do not suit the net, the difference can be larger. A linker with two different ends keeps the requested direction between nodes of different types, and a file without a space group gives every node a type of its own | `src/pormake/assembly/orientation.py`, `src/pormake/assembly/joint_net.py`, `src/pormake/assembly/settling.py` |
| Rounding errors can still choose the arrangement of a very crowded structure | With errors of about 3e-5 ångström in the scaled net, `fof` with `N386`, `N12` and `E139` (strain 5.0) gets another arrangement with the same strain. None of 81 other structures did. With errors ten times as large, 2 of 42 random structures changed | `src/pormake/assembly/choice.py`, `src/pormake/assembly/twist.py` |
| Large cells take time to settle | HKUST-1 in a doubled cell with 4992 atoms took 1.0 seconds instead of 0.6, and up to twice as long on a busy computer. Many orientations to try and low symmetry cost more: ZIF-7, with only 348 atoms, took 1.6 seconds, and the slowest of 110 random structures, with 9240 atoms, 16 seconds | `src/pormake/assembly/settling.py` |
| A net with a large cell can take many minutes when the blocks do not suit it well | Of the 1,366 three-dimensional RCSR nets that are downloaded and not bundled, 13 were not finished after five minutes, with blocks of the right number of connections: `scc-a`, `ttb-a`, `sfs-a`, `ucy`, `aed-a`, `num`, `kum-a`, `nun`, `soa`, `gng`, `nul`, `moo-a` and `fav`. With `settle=False`, `scc-a` and `ttb-a`, with more than 11,000 atoms, take less than half a minute | `src/pormake/assembly/settling.py` |
| Layers and rods of a net are stacked right above each other | The distance between them is the `gap` of `Builder.build`. `stack_layers` changes the stacking of a finished framework; the builder does not predict which stacking a material prefers | `src/pormake/assembly/layers.py`, `src/pormake/packing/packing.py` |
| Some nets can fold up without changing any bond length or angle, so the blocks do not determine their volume | The net is held at about half of its regular volume, and a warning says so. When blocks settle, such a net keeps its volume; one that folds up only then, which `info["folded"]` shows, is held at half of the largest volume that its bonds allow. If its atoms have no symmetry either, rounding errors can decide between shapes that are nearly as good | `src/pormake/assembly/scaler.py`, `src/pormake/assembly/settling.py` |
| Node orientations are chosen with simple models of the net, and above 5000 combinations not all are tried | The structure with the least strain among up to 18 finished ones is selected and settles. If strain remains, up to 3 others settle as well. The result is reproducible, but it may not be the best one | `src/pormake/assembly/orientation.py`, `src/pormake/assembly/cells.py` |
| A more symmetric arrangement is preferred to a less symmetric one with less strain if the shapes of the blocks can explain the difference | [`nbo` with `N409` and `E14` stays cubic](numerics.md#which-of-two-arrangements-is-taken) with a strain of 1.00, like MOF-101, although 0.83 is possible in a rhombohedral cell. A material that does prefer the lower symmetry comes out too symmetric | `_choose` in `src/pormake/assembly/settling.py` |
| A better arrangement may need a supercell. One is tried only if a simple model of the joints promises a gain, or if a bent linker joins a node to its own image and strain remains. Only doubled cells are tried | Some structures would settle with less strain in a supercell, and nothing says so. In 25 random structures without such a promise, a doubled cell was better for 5, by a strain of 0.2 to 0.8 per bond, and worse for 6. In 61 structures, the model promised no further gain from tripled cells | `src/pormake/assembly/orientation.py`, `src/pormake/assembly/cells.py` |
| A chiral node block without a stereocenter may be replaced by its mirror image: if that fits its slot better by an RMSD of 0.03 in the finished structure, or if strain or an overlap otherwise remains after the blocks have settled. Handedness that comes from hindered rotation, as in binaphthyls, is not recognized | `info["mirrored"]` lists these nodes, and `mirror=False` prevents it | `src/pormake/assembly/mirroring.py`, `mirror_gain` in `src/pormake/assembly/fits.py` |
| When finite blocks are combined with rods or sheets on a 2D net or a chain, the net must determine how each finite block divides its connection points among its neighbors | `PeriodicBuildError` that names the slot. A chain has no place for a unit that is also bonded to the sheet at its own height; its crystal can still be rebuilt | `src/pormake/rods_sheets/along_rods.py` |
| On a 3D net, a rod needs as many connection points per period as its strand has bonds | `PeriodicBuildError` with both numbers; repeating the net along the strand may help. If several choices of edges are possible, as in `pcu`, the user has to say which ones the rod takes. Strands that wind around each other are refused | `src/pormake/rods_sheets/on_strands.py` |
| With finite blocks or with rods on strands, up to 24 ways to join the blocks are evaluated in full | The best one can be missed. Of two real crystals, one came out right, and one with the right bonds and a volume that is 2.7 % too small, as one of four arrangements that fit nearly as well | `src/pormake/rods_sheets/wiring.py` |
| `rank_nets` compares shapes and does not build every net | A net at the top can be built, but another one may form. The net of a crystal can be missing if it has several edge types and fits the blocks only after they have settled, or if two blocks alternate on equivalent nodes and RCSR has no name for that | `src/pormake/ranking/nets.py` |
| The periodic search covers one rod on 2D nets with one kind of node, or one sheet on a chain, with at most one kind of linker | For mixed nodes, several sheets or rods on strands, give the net to `PeriodicBuilder` yourself. The [search limits](numerics.md#which-nets-suit-blocks) can leave out a layer that needs a large cell or a large change of angles | `src/pormake/ranking/nets.py` |
| `rank_blocks` compares shapes and the elements at the ends, and does not build every block | A block at the top has room in the crystal, but its charge or its chemistry may not suit it. One that was not built may fit as well, especially in a flexible framework or if it is much longer than the unit | `src/pormake/decomposer/exchanges.py` |
| Removing linkers or nodes does not move their neighbors | The structure next to a defect is that of the perfect framework, with caps | `src/pormake/assembly/exchange.py`, `src/pormake/assembly/defects.py` |
| Blocks can be taken out of a finished framework only as long as it is known which atoms belong to them | `ValueError` if atoms were added or deleted, or have moved more than 2.5 ångström relative to their block. Without `info`, for example after reading a CIF file, use `decompose` first | `src/pormake/assembly/whole_framework.py`, `src/pormake/assembly/owners.py` |
| A defect has one cap for metal atoms and one for all others | Two different metals get the same one. Only the atom at the end counts: `N16` and `N419` end in the carbon atoms of their carboxylates, so these become formates and take no water, although a crystal may have water there | `src/pormake/assembly/capping.py` |
| A block with caps that was saved to a file and read again is an ordinary block | An overlap between two of its caps is not reported, and a permutation given for it cannot move the cap to the other end | `BuildingBlock.caps` in `src/pormake/blocks/building_block.py` |
| In a net with rods or sheets, a node that is bonded without linkers can only be removed if none of its neighbors is, and if it has no linker at all | `ValueError` that says which slot is meant; `draw_nodes` does not draw such nodes | `find_refusal` in `src/pormake/assembly/capping.py` |
| All periods of a rod or sheet need the same linkers, except for those that are left out, and a rod or sheet can only be left out as a whole | `PeriodicBuildError` that names the slots | `src/pormake/rods_sheets/parallel_task.py`, `src/pormake/rods_sheets/placed_blocks.py` |
| `PeriodicBuilder` needs one connection point per bond | It refuses a block with several bonds at one point. When a framework contains a rod or sheet, `decompose` keeps the points separate | `src/pormake/rods_sheets/periodic_builder.py`, `src/pormake/decomposer/units.py` |
| Rods and sheets need an atom at every connection point | `PeriodicBuilder` refuses blocks with open ends, except those that `remove_linkers`, `remove_nodes`, `cap_ends` and `vacancy` make | `src/pormake/rods_sheets/sites.py` |
| Building blocks are rigid | Flexible frameworks such as MIL-53 get the ideal angles of their blocks. One cell length of MIL-53(Al) comes out 3.7 % too long | `src/pormake/rods_sheets/refinement.py` |
| A finite node or linker can meet several parallel rods at different heights | If the usual search fails, whole groups of bonds are tried for finite blocks joined directly to rods. The rods must share a coordinate frame up to axis reversals and a common rotation. The search uses one common period and can double a mixed layer along one or both axes. Set `max_enlarged_atoms=0` to keep one cell | `src/pormake/rods_sheets/rod_neighbors.py`, [work limits](numerics.md) |
| Rods and sheets often fit in several ways that are equally good | `PeriodicBuilder.build` returns one of them and says so in the log; `build_all` returns all that were found, at most 48 | `src/pormake/rods_sheets/arrangements.py` |
| A rod or sheet keeps its handedness only if it has a stereocenter: a C, Si, P or S atom with four different groups. Groups that differ only in the metal atoms they hold do not count | Other blocks may be mirrored. `info["mirrored"]` lists them, and `mirror=False` prevents it | `PeriodicBlock.stereocenters` in `src/pormake/blocks/periodic_block.py` |
| Bent linkers between rods or sheets are all turned by the same angle to avoid overlap. This bends their bonds to the blocks, so such an arrangement is returned only if it fits better than all that have room without bending | Some combinations still overlap, and a warning says so | `src/pormake/rods_sheets/making_room.py` |
| The web page offers a rod only on the strands that `list_strands` finds in the edge classes of the net, and only for an entire node type. With more than 11 edge classes, strands that need many of them can be missing | Lower the symmetry until the nodes and edges of the rod have types of their own, or use Python, where the blocks of all slots can be given | `src/pormake/rods_sheets/strand_choices.py`, `src/pormake/web/static/choices.js` |
| The web page accepts rods and sheets only with periods of at least 1 Å, and shows at most 30,000 atoms in all arrangements together | A message says so; use Python for larger ones | `src/pormake/web/catalog.py`, `src/pormake/web/builds.py` |
| 14 RCSR records contradict themselves and are rejected: the nets `kpc-a`, `laf`, `qyc`, the layers `cmi-c*`, `cmt`, `hcb-c3**`, `hcb-c7*`, and the rods `qal`, `qbe-z`, `qca`, `qcb`, `qkb`, `qkt`, `qqs` | `NetConnectivityError` with the reason (RCSR data of 2026-12-24) | `src/pormake/nets/connectivity.py` |
| 12 RCSR records do not say how many separate nets they describe, and are consistent with two numbers: the layers `kgm-ww`, `sql-c**`, `sql-w12`, `sql-ww`, `sql-ww*`, `sql-ww**`, `wvs`, `wvx`, `zza`, `zzb`, `zzd`, and the rod `qaa` | `NetConnectivityError` that names both numbers. The user chooses one: `database.get_topo("sql-ww", copies=2)` | `src/pormake/nets/connectivity.py` |
| For woven and interpenetrating nets, nothing in the source tells how the parts are entangled | The net has the right connections, but strands may pass each other differently than in RCSR | `src/pormake/nets/missing_edges.py` |
| A ring or cage that is alone in its cell, or only interlocked with others as in the RCSR nets `qae` and `pcu-y`, is a net in which nothing repeats. No bond says how large the cell is and how the molecules lie | It is built, and `info["doubts"]` says that the blocks do not determine the volume. The symmetry of the net is not used for the blocks to settle, and a node with three connection points and the shape of a bowl can open to the wrong side, which bends its bonds | `src/pormake/assembly/joint_net.py` |
| Some bundled blocks come from disordered or incomplete crystals, and their files do not show what is correct. [The list](data-sources.md#blocks-that-are-doubtful) has the details | The composition and the charge of structures built from them can be wrong. Hydrogen may be missing on oxygen atoms at metals: `N18`, `N66`, `N69`, `N73`, `N95`, `N122`, `N169`, `N177`, `N179`, `N182`, `N226`, `N233`, `N268`, `N269`, `N272`, `N275`, `N287`, `N305`, `N326`, `N329`, `N348`, `N380`, `N391`, `N401`, `N432`, `N478`, `N508`, `N541`, `N554`, `N582`, `N583`, `N589`, `N602`, `N619`, `N624`. On acids or methanol: `N209`, `N261`, `N273`, `N363`. Other ligands of a metal atom are missing: `E74`, `E103`, `N327`, `N332`, `N395`, `N428`, `N476`. Alternative positions of disordered atoms are mixed: `N26`, `N320`, `N370`, `N647`. Some distances are impossible: `N71`, `N191`, `N207`, `N565`. An element is probably wrong: `E122`, `N206`, `N293`, `N426`, `N640`. There is one hydrogen atom too many: `N160`. The bonds at the connection points may be double bonds: `E183` | `src/pormake/database/bbs/` |
| How linkers are turned about their axes follows from neither the blocks nor the net | `verify` reports large displacements for crystals whose linkers are rotated out of the plane, and says separately how close the atoms would be if they were rotated as in the crystal. `Decomposition.build` is not a test but a tool, and takes the rotations from the crystal | `src/pormake/decomposer/movement.py` |
| Neither the blocks nor the net tell how a linker bends or how a node is turned: the builder points the connection points of a node at its neighbors | Crystals with bent linkers, such as MOF-801 or zeolitic imidazolates, are rebuilt with atoms 0.5 Å to 3.5 Å from their positions in the crystal. Blocks and net are right, which `verify` says first. It compares the blocks where the net puts them, and separately after they have settled, which brings most of them to their positions. `Builder.build` settles the blocks, too, but it does not know which connection point of a node belongs to which linker, so it may orient them differently | `src/pormake/decomposer/rebuild.py`; the design names [what the builders would need](../superpowers/specs/2026-12-24-decomposer-design.md) |
| Neighboring rods and sheets can have different orientations only in a supercell of up to four cells of the net, two in each direction | Crystals with three differently oriented rods in a row are rejected or come out with bent bonds | `src/pormake/rods_sheets/larger_cells.py` |
| `PeriodicBuilder` does not find every arrangement of parallel rods | For about one in fifty frameworks of a random sample, all arrangements that it finds differ from the crystal. Linkers that hold the same rod in several places, as in STA-12, are not built at all on a layer. Where the bonds are known from a crystal, both are built | `src/pormake/rods_sheets/periodic_joints.py` |
| Some crystals of rods or sheets are strained, or can breathe without any strain | Built from its bonds, one in eight has a cell length or angle that differs by more than 2 % from the crystal, see [verification.md](verification.md#rods-and-sheets-in-all-directions) | `src/pormake/rods_sheets/block_net.py` |
| Files that list several positions of disordered atoms with full occupancy | `decompose` leaves out the second position if it is equal to the first one, and says so in a warning. Otherwise it refuses the file and names the atoms, as nothing tells which belong together. `ambiguous="accept"` takes the most likely arrangement. | `src/pormake/decomposer/disorder.py` |
| Known nets have no parallel edges | Several linkers between the same two nodes are reported as such. The known net without them is only named. The framework is built on the net of the crystal, or on an embedding generated from its connectivity | `src/pormake/decomposer/framework_net.py` |
| A choice among disordered positions can break every framework into molecules | With `ambiguous="accept"`, `decompose` tries to keep paths through the disordered parts. This limited search can miss an arrangement, and the file cannot tell whether the composition or net of a guess is right | `src/pormake/decomposer/disorder.py`, `src/pormake/decomposer/connecting.py` |
| Chains and layers of rods | `verify` skips chains. For a layer of rods it needs the cell in the plane and the centers of the blocks from the crystal. A point at the center of a block gives no direction for the initial turn, so the check reports why it could not rebuild that layer. | `src/pormake/decomposer/any_directions.py` |
| New blocks in a crystal say nothing about its packing | `Decomposition.replace` keeps the arrangement of interpenetrating nets, and the distance and lateral offsets of layers. A linker of another size may pack differently, or with another number of nets, which is not searched for. Atoms that overlap are named, and `framework=0` builds one net alone. If a new block is so large that others have to give way, the search ends at one of several arrangements, and another order of the atoms can decide which. Two versions of NumPy with different BLAS libraries agree in all of 392 replacements. Where the strain hardly depends on the cell, its volume can differ by 0.1 %, as in 1 of 337 other replacements | `src/pormake/rods_sheets/changed_net.py` |
| Frameworks whose metal atoms are joined through single atoms in every direction in which they repeat, such as phosphates and dense oxides, have no separate clusters, rods or sheets | Every metal atom becomes a unit, and so do the phosphate groups and whole ligands. A warning says so. The inorganic part is rigid, so only ligands of about the same size can be replaced | `src/pormake/decomposer/cutting.py` |
| Defects are not named as such | A cluster next to a missing linker becomes a unit of its own with fewer connection points. The framework is built again correctly, but its net is that of the crystal with its defects: it has no known name, or that of another net (MOF-5 in a doubled cell without one linker is `fsg`). Nothing says that it is `pcu` with a defect. There is a warning if two clusters differ by nothing but hydrogen atoms and the number of their connection points. Partial occupancies are counted as present, which the summary says | `src/pormake/decomposer/decomposition.py` |

# What PORMAKE can do, and why

> Choose a net and a few building blocks, and get the crystal.

This is all that PORMAKE does, and all that you have to know to begin. Everything on this
page was added because the sentence did not hold for somebody. Each section answers one of six
questions, and [the Handbook](handbook/purpose.md#why-each-part-exists) explains where version 0.2
fell short.

1. [Can I trust the structure?](#1-can-i-trust-the-structure)
2. [Can my material be built?](#2-can-my-material-be-built)
3. [Which net and which blocks?](#3-which-net-and-which-blocks)
4. [What if the crystal is not perfect?](#4-what-if-the-crystal-is-not-perfect)
5. [Can I start from a crystal?](#5-can-i-start-from-a-crystal)
6. [Can I work without a script, or with thousands of structures?](#6-can-i-work-without-a-script-or-with-thousands-of-structures)

Names in the Python column belong to `pormake`, and `info` refers to `framework.info`.
Command-line options belong to `pormake build` unless another subcommand is named. *Since* is the
version that introduced each feature. Some options on older functions were added later; see [CHANGELOG.md](../CHANGELOG.md).

## 1. Can I trust the structure?

This happens automatically. The same script as before gives a better structure, and there are options to turn it off.

| What it does | Since | Python | Command | Web page | More |
| --- | --- | --- | --- | --- | --- |
| Turns each node until it fits its place, and scales the net to the blocks | 0.2 | `Builder.build(accuracy=)`, `Locator`, `Scaler` | `pormake build` | Build | [HKUST-1](examples.md#1-construction-of-hkust-1), [RMSD](examples.md#4-calculation-of-rmsd-between-node-and-building-block) |
| Orients linkers and nodes to suit their neighbors, and equivalent ones in the same way | 1.0 | `Builder.build(optimize_orientation=)` | | More options | [MOF-5](examples.md#9-orientation-of-linkers-and-nodes-mof-5) |
| Lets all blocks settle together with the cell until their bonds are right | 1.0 | `Builder.build(settle=)`, `info["settled"]`, `info["before_settling"]` | `--no-settle` | More options | [ZIF-8](examples.md#13-bent-linkers-zif-8) |
| Uses a supercell of the net if the blocks need one | 1.0 | `Builder.build(max_enlarged_atoms=)`, `PeriodicBuilder.build(max_enlarged_atoms=)`, `info["supercell"]` | `--max-enlarged-atoms` | More options | [MOF-5](examples.md#9-orientation-of-linkers-and-nodes-mof-5) |
| Uses the mirror image of a chiral block where it fits better | 0.2 | `Builder.build(mirror=)`, `PeriodicBuilder.build(mirror=)`, `info["mirrored"]` | `--mirror` | More options | [Rods](examples.md#11-rods-and-sheets) |
| Reports poor fits, and changes of partner element or number of bonds at cut bonds | 1.0 | `find_doubts`, `info["strain"]`, `info["max_rmsd"]`, `info["max_joint_length"]`, `info["min_contact"]`, `info["max_twist"]`, `info["loose_cell"]` | printed after a build | All numbers | [Numbers of a build](examples.md#numbers-of-a-build) |
| Adds atoms that the crystal structures of some blocks lacked. Can be turned off | 1.0 | `Database(repaired=)` | | | [List of changes](../CHANGELOG.md#corrected-building-blocks) |
| Makes blocks exactly symmetric, only on request | 1.0 | `Builder.build(symmetrize=)`, `BuildingBlock.find_symmetry`, `BuildingBlock.symmetrized` | `--symmetrize` | More options | [Exact symmetry](examples.md#16-blocks-with-exact-symmetry) |
| Builds the same arrangement again, or one that you specify | 0.2 | `Builder.build(permutations=)`, `info["permutations"]` | | Turn a block in the 3D view | [MOF-5](examples.md#9-orientation-of-linkers-and-nodes-mof-5) |

## 2. Can my material be built?

A net with a block on each node and edge describes MOFs with clusters. These functions let the
same description hold for other materials.

| What it does | Since | Python | Command | Web page | More |
| --- | --- | --- | --- | --- | --- |
| Builds a framework from finite blocks | 0.2 | `Builder`, `Builder.build_by_type`, `Database`, `Framework`, `Framework.write_cif`, `Builder.build(wrap=)` | `pormake build`, `--node`, `--edge`, `--output` | One structure | [HKUST-1](examples.md#1-construction-of-hkust-1) |
| Loads your own building block from a file or from memory | 0.2 | `BuildingBlock`, `BuildingBlock.from_atoms` | a path that ends in `.xyz` | Add .xyz file | [Custom blocks](examples.md#6-custom-building-block) |
| Loads your own net from a file or from memory | 0.2 | `Topology`, `Topology.from_net`, `read_cgd_nets` | `pormake web --nets` | Add a .cgd file | [Any net](examples.md#7-any-net-of-rcsr-by-name) |
| Puts a single atom of any element on a node, in 15 geometries | 1.0 | `single_atom`, and names such as `N_octahedral_Fe` | the same names | Single atom of any element | [ZIF-8](examples.md#13-bent-linkers-zif-8) |
| Builds ZIFs and zeolites with bent linkers | 1.0 | the linkers `E_2-methylimidazolate` and `E_oxide` | the same names | the same names | [ZIF-8](examples.md#13-bent-linkers-zif-8) |
| Builds layers, such as those of 2D COFs | 1.0 | `Builder.build(gap=)` | | a net such as hcb | [Layers](examples.md#8-layers) |
| Builds with infinite rods and sheets, including next to finite blocks | 1.0 | `PeriodicBuilder`, `PeriodicBuilder.build_all`, `PeriodicBuilder.build(seconds=)`, `PeriodicBuilder.build(wrap=)`, `PeriodicBlock`, `stack` | `--arrangement` | a net such as sql or stack | [Rods and sheets](examples.md#11-rods-and-sheets) |
| Finds rods and sheets from published crystals | 1.0 | `find_periodic_blocks`, `load_periodic_block` | `pormake topology` | Building blocks | [Rods and sheets](examples.md#11-rods-and-sheets) |
| Places rods along the strands of a 3D net | 1.0 | `find_strands` | | Rods take | [Rods and sheets](examples.md#11-rods-and-sheets) |
| Holds molecules together with hydrogen bonds | 1.0 | the linkers `E_carboxylic_acid_pair` and two others | the same names | the same names | [Their names](../skills/pormake/references/blocks.md) |
| Binds a metal atom to two atoms of one linker | 1.0 | linkers such as `E_oxalate` | the same names | the same names | [Their names](../skills/pormake/references/blocks.md) |
| Writes partial charges of blocks into the CIF file | 0.2 | charges in a building block file | | | [Partial charges](examples.md#15-partial-charges) |

## 3. Which net and which blocks?

| What it does | Since | Python | Command | Web page | More |
| --- | --- | --- | --- | --- | --- |
| Loads nearly every net of RCSR by name | 1.0 | `Database.get_topo`, `Database(download=)`, `Database(rcsr_files=)`, `Database.update_topologies`, `Database.get_topo(copies=)` | the same names, `--copies` | Net | [Any net of RCSR](examples.md#7-any-net-of-rcsr-by-name) |
| Lists nets for blocks with, say, three and four connection points | 1.0 | `Database.find_topologies` | `pormake nets 3 4`, `--periodicity`, `--show` | Find nets for your blocks | [Command](examples.md#command-line-and-web-page) |
| Ranks nets by how well they suit your blocks | 1.0 | `rank_nets` | `pormake nets N10 N409`, `--linker` | Find nets for your blocks | [Command](examples.md#command-line-and-web-page), [rods](examples.md#11-rods-and-sheets) |
| Ranks blocks by how well they suit a net | 1.0 | `Locator.calculate_rmsds`, `Locator.calculate_rmsd` | `pormake topology`, `--fits` | beside each type of node | [RMSD](examples.md#4-calculation-of-rmsd-between-node-and-building-block) |
| Describes the node and edge slots of a net | 0.2 | `Topology.describe` | `pormake topology` | Net | [HKUST-1](examples.md#1-construction-of-hkust-1) |
| Uses your own folders of nets and blocks | 0.2 | `Database(topo_dir=)`, `Database(bb_dir=)` | `pormake web --nets`, `--building-blocks` | | [Command](examples.md#command-line-and-web-page) |

## 4. What if the crystal is not perfect?

PORMAKE does not know which defects, how many interpenetrating nets, or which stacking a material has. You choose, and it takes care of the bonds and open ends.

| What it does | Since | Python | Command | Web page | More |
| --- | --- | --- | --- | --- | --- |
| Puts a different block on individual slots | 0.2 | `Builder.make_bbs_by_type` | | Click a place in the 3D view | [Chimera MOFs](examples.md#3-construction-of-chimera-mof) |
| Separates slots that the net makes equivalent, so that they can take different blocks | 1.0 | `maximal_subgroups`, `lower_symmetry`, `to_p1` | | Lower the symmetry | [Lower symmetry](examples.md#10-more-freedom-by-lowering-the-symmetry) |
| Builds a supercell of the net before placing blocks | 0.2 | `Topology.__mul__`, written `net * 2` | `--supercell` | Unit cells along a, b, c | [Missing linkers](examples.md#12-missing-linkers-and-clusters) |
| Removes linkers or clusters, chosen or at random | 1.0 | `remove_linkers`, `remove_nodes`, `draw_linkers`, `draw_nodes` | `--remove`, `--remove-linkers`, `--remove-nodes`, `--seed` | Take out linkers or clusters | [Missing linkers](examples.md#12-missing-linkers-and-clusters) |
| Closes open ends with hydrogen, water or another cap | 1.0 | `remove_linkers(cap=)`, `remove_linkers(metal_cap=)`, `cap_ends`, `vacancy` | `--cap`, `--metal-cap` | Take out linkers or clusters | [Missing linkers](examples.md#12-missing-linkers-and-clusters) |
| Enlarges a finished framework, or removes linkers or clusters from it | 1.0 | `remove_blocks`, `draw_blocks`, `make_supercell` | | Larger cell and defects | [Missing linkers](examples.md#12-missing-linkers-and-clusters) |
| Builds interpenetrating nets, or finds how many fit | 1.0 | `interpenetrate`, `max_interpenetration` | `--interpenetrate`, `--inverted` | Interpenetrating nets | [Command](examples.md#command-line-and-web-page) |
| Changes the stacking of layers | 1.0 | `stack_layers` | `--stacking`, `--slip`, `--spacing`, `--direction` | Stack the layers | [Command](examples.md#command-line-and-web-page) |

## 5. Can I start from a crystal?

| What it does | Since | Python | Command | Web page | More |
| --- | --- | --- | --- | --- | --- |
| Finds the blocks and the net of a CIF file, and accounts for every other atom | 1.0 | `decompose`, `Decomposition`, `Decomposition.summary`, `decompose(name=)`, `decompose(database=)`, `decompose(block=)` for a file with several structures | | Crystal to blocks | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Verifies the result by rebuilding the crystal | 1.0 | `Decomposition.verify` | | Proof | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Replaces a block and builds the new crystal | 1.0 | `Decomposition.replace`, `Decomposition.build` | | Blocks from the crystal | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Ranks the blocks that could take the place of a unit | 1.0 | `Decomposition.rank_blocks` | | Find the best | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Cuts by another convention, or at bonds that you choose | 1.0 | `decompose(convention=)`, `Decomposition.nets`, `cut_blocks` | | Nets under other conventions, Cut by hand | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Reads disordered and incomplete files | 1.0 | `decompose(ambiguous=)`, `decompose(solvent=)`, `decompose(hydrogen=)`, `decompose(bonds=)`, `decompose(hydrogen_bonds=)`, `DecompositionError` | | More options | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Saves the net and blocks with the partners of all copies at each cut | 1.0 | `Decomposition.write` | | Download all | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |

## 6. Can I work without a script, or with thousands of structures?

| What it does | Since | Python | Command | Web page | More |
| --- | --- | --- | --- | --- | --- |
| Offers the same on a local web page | 1.0 | | `pormake web`, `--host`, `--port`, `--no-browser`, `--offline`, `--max-atoms`, `--max-memory`, `--max-seconds` | all of it | [Command](examples.md#command-line-and-web-page) |
| Builds every combination of blocks and compares them in a table | 1.0 | a loop over `Builder.build_by_type` | | Many structures | [Command](examples.md#command-line-and-web-page) |
| Takes many crystals apart and collects their blocks | 1.0 | `Library` | | | [Taking a crystal apart](examples.md#14-taking-a-crystal-apart) |
| Teaches AI agents how to choose blocks, build structures, and check them | 1.0 | | | | [Skill](../skills/pormake/SKILL.md) |
| Turns off the messages, or writes them to a log file | 0.2 | `log` | `--verbose` | | [Numbers of a build](examples.md#numbers-of-a-build) |
| Keeps version 0.2 scripts working | 1.0 | `utils` and the old module paths | | | [What stays the same](../README.md#what-stays-the-same-in-new-versions) |

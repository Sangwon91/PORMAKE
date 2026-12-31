# Changelog

All notable changes to **PORMAKE** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation

- PORMAKE has a site: [pormake.dartwork.io](https://pormake.dartwork.io) builds crystals in the
  browser and has examples, guides and an API reference. The README and the page on PyPI lead to it.

## [1.0.0] - 2026-12-31

### Changes that affect existing scripts

From version 1.0 on, scripts that work keep working until version 2.0. The README explains [what
this promise includes](./README.md#what-stays-the-same-in-new-versions).

Apart from the eight nets below, slot numbers are the same as in 0.2.3, so `bbs[33] = block` still
means the same slot. The names of the public classes and methods are the same as well, except for
the older decomposer. Please check these points:

- **Building blocks that you extracted with the decomposer can be wrong.** In a crystal whose cell
  angles are not all 90°, `pormake.experimental.decomposer` put the connection points (`X`) in the
  wrong place; the other atoms are right. In the bundled blocks, the median error was 0.4 Å, and
  the largest 1.2 Å. In any crystal, an atom with several cut bonds got only one `X`, and a metal
  cluster bonded directly to its periodic image in the next cell received no `X` for those bonds.
  PORMAKE cannot correct your files. *What to do:* extract these blocks again with
  `pormake.decompose`, and rebuild the structures that use them.
- **`pormake.experimental` is gone.** `pormake.decompose` does what its `MOFDecomposer` did. *What
  to do:* update your scripts as shown [below](#removed).
- **A framework can be built on a supercell of the net.** The blocks of MOF-5 and others only fit
  together if neighbors alternate, which a single unit cell of `pcu` cannot accommodate. `Builder`
  then builds on a doubled cell as well and returns that structure if it is clearly less strained:
  MOF-5 comes out with 424 atoms in Fm-3m, as in the crystal, and no longer with 53 atoms and
  rings that are twisted by 90°. `info["supercell"]` gives the repeat counts along the three cell
  axes. The slots of the first cell keep their numbers, and those of the added cells follow. The
  same is done for bent linkers if strain remains, as in metal formates on `pcu` or for
  isophthalate between paddlewheels on `sql`. *What to do:* nothing, or pass
  `max_enlarged_atoms=0` to always keep the cell of the net.
- **653 of the 867 bundled building blocks have changed, so unit cell sizes change.** 570 of them
  had the error described above. 58 others were drawn by hand with 1.54 Å for every bond, benzene
  rings and triple bonds included, which made cells up to 5 % too large. The names, and the
  indices of all atoms, are the same. [Below](#corrected-building-blocks) is the full list. *What
  to do:* do not mix structures from this version with older ones in the same study. To reproduce
  an old result, take the old file from the repository, for example with
  `git show v0.2.3:src/pormake/database/bbs/E14.xyz > E14.xyz`, and load it with
  `BuildingBlock("E14.xyz")`, or give a folder of such files to `Database(bb_dir=...)`. Then build
  with `settle=False` and `max_enlarged_atoms=0`, because settling also changes the cell size for
  the old blocks.

  | Material | Cell lengths in 0.2.3 (Å) | Now (Å) | Crystal (Å) |
  | --- | --- | --- | --- |
  | HKUST-1 | 27.14 | 26.37 | 26.34 |
  | MOF-5 | 26.49 | 25.93 | 25.82 |
  | UiO-66 | 19.86, 21.33, 21.11 | 20.72 | 20.75 |
  | UiO-67 | 26.16, 27.99, 27.73 | 26.90 | 26.88 |

  The crystals are cited in the [Handbook](./docs/handbook/verification.md#check-a-build-by-hand).
- **Missing atoms were added to 59 building blocks, changing the composition of their
  structures.** Crystal structures often omit hydrogen atoms, and these blocks were cut from such
  crystals. 57 received hydrogen atoms: on metal-bound water, hydroxide, nitrogen, acids,
  alcohols, and CH₂ and CH₃ groups. `N356` received the second oxygen atom of a carboxylate, and
  `N448` received the two oxygen atoms of the uranyl ion. The best known one is `N419` of UiO-66:
  its Zr₆ cluster has four oxides and four hydroxides now, Zr₆O₄(OH)₄ instead of Zr₆O₈.
  [Below](#corrected-building-blocks) is the full list. The names, the connection points, and the
  positions and indices of all other atoms except 16 hydrogen atoms are unchanged. *What to do:*
  nothing, or load these blocks without the added atoms with `Database(repaired=False)`, to
  compare with older structures. That option does not undo the corrections of the connection
  points above.
- **Saved `permutations` no longer apply.** The order in which a node lists its neighbors is now
  well defined: by ascending slot number. Before, it came from an unstable sort. *What to do:*
  build once without `permutations`, and save `framework.info["permutations"]` again. A warning
  appears when a permutation fits much worse than the best one.
- **The geometry of structures has changed.** Linkers, and nodes that fit their slot in several
  ways, are now rotated so that neighboring groups adopt their preferred dihedral angle: a
  carboxylate lies in the plane of a benzene ring, and two rings are twisted by about 40°. Bent
  linkers such as imidazolate rotate so that their bonds align with those of the nodes. Node
  blocks can shift slightly off the node positions of the net if that closes gaps between blocks
  without making atoms overlap. Linkers and clusters that are equivalent in the net are oriented
  in the same way, so most structures have higher symmetry. If the bonds are still bent after the
  blocks have settled, a few other orientations of the nodes are tried. Which atoms are bonded
  does not change. *What to do:* nothing, or pass `optimize_orientation=False` to `Builder.build`
  or `build_by_type` to keep the orientation arbitrary and the nodes in place, as before.

  58 structures were built with 0.2.3 and with this version, here without the settling described
  next (`settle=False`). The longest bond between two blocks fell from 1.70 to 1.56 Å in the
  median, and from 7.69 to 3.95 Å in the worst structure. Atoms closer than half the sum of their
  van der Waals radii occur in 8 structures instead of 28, and no cell collapses any more (2
  before). In 8 structures the nodes fit slightly worse (`max_rmsd`), in 8 others better.
- **Blocks move off the edges of the net, and the cell changes with them.** Until now, every
  linker lay on the straight line between two nodes, which bends the bonds of a bent linker.
  Now all blocks settle at the end of a build: they move and rotate as rigid units, together
  with the cell, until the bonds between them have the right length and direction. Which atoms
  are bonded, the handedness of each block and the permutations stay the same. *What to do:*
  nothing, or pass `settle=False` to keep the blocks on the edges of the net.

  | Material | On the edges of the net (Å) | Settled (Å) | Crystal (Å) |
  | --- | --- | --- | --- |
  | ZIF-8 | 16.78 | 16.97 | 17.01 |
  | ZIF-7 | 23.77, 14.56 | 22.86, 15.70 | 22.99, 15.76 |
  | Faujasite, SiO₂ | 23.57 | 24.34 | 24.26 |

  The cells of HKUST-1, MOF-5, IRMOF-10, UiO-66 and UiO-67 do not change. Of 114 structures with
  blocks chosen at random among those that fit the nodes, 105 changed. The median of the new
  `info["strain"]`, the average distortion of the bonds between blocks, fell from 12.7 to 2.3, and
  atoms overlapped in 46 structures instead of 79. No overlap appeared or grew in any of them. Of
  94 structures whose symmetry was measured, 6 gained symmetry and 1 lost some. The blocks of that
  one do not fit its net.

  Blocks that were cut from the same crystal fit together without gaps or bent bonds. If this fit
  leaves no degree of freedom, the builder keeps it, even if a ring is then tilted away from its
  preferred angle or the cell is smaller than the scaling of the net suggests. A ring that is free
  to rotate about its bonds still adopts the angle that fits the atoms around it.
- **`Builder` raises `ValueError` for blocks that do not match the net:** a block with the wrong
  number of connection points, a missing node block, a linker for an edge type that the net does
  not have, or a permutation that is not a valid order of the connection points. Before, such a
  linker was silently ignored, and the other cases failed later or gave a wrong structure. *What
  to do:* correct the input that the message names.
- **Eight names now refer to different nets:** `dnv`, `fnf`, `msx`, `pti`, `tfm`, `xay`, `xbo` and
  `ydq`. The old files did not describe the nets that RCSR publishes under these names. *What to
  do:* do not use old results under these names. Four of the old nets have different names in
  RCSR: use `dnc` for the old `dnv`, `dnf` for `fnf`, `zbd` for `xbo`, and `ydq-a` for `ydq`;
  their slot numbers can differ. RCSR does not list the other four.
- **Five nets had wrong edges:** `hjm`, `sxt`, `ulf`, `yyz` and `dng-a`. Their names
  and slots are the same, but edges joined the wrong nodes. *What to do:* build
  structures on these nets again.
- **Unknown names of nets now trigger a download.** `Database.get_topology` asks RCSR for a net
  that is not in the directory. *What to do:* nothing, or use `Database(download=False)` or the
  environment variable `PORMAKE_OFFLINE=1` to prevent any connection.
- **A name that does not exist raises a subclass of `KeyError`**: `TopologyNotFoundError` or
  `BuildingBlockNotFoundError`. Before, it was a plain `Exception`. If a net is not bundled and
  RCSR cannot be reached, the error is an `RcsrError`. *What to do:* nothing if you catch
  `Exception`.
- **A bond without its type in the file of a building block is an error**, such as `0 1` instead of
  `0 1 S`. Before, the line was skipped, and the bond was missing in every structure. *What to
  do:* add the type, or remove the whole list to have the bonds worked out from the distances.
- **`write_cif` raises an error when it cannot write.** Before, it logged a message and continued.
  A charge that is not a number is such a case; it was written as `nan`.
  An existing file is then left unchanged. *What to do:* catch the error if a script must
  continue.
- **`write_cif` appends `.cif` to a name without it and never replaces a part of the name.**
  `MOF-1.5` becomes `MOF-1.5.cif`; before, it became `MOF-1.cif`. *What to do:* check scripts that
  read files under the shortened name.
- **`Builder.build` raises `TypeError` for an unknown argument.** Before, a misspelled argument
  was ignored. `accuracy`, `wrap` and `optimize_orientation` are now keyword-only.
- **PORMAKE no longer writes a `runtime.log`.** *What to do:* call
  `pm.log.start_file_log("runtime.log")` if you want the file.
- **Python 3.12 or newer is required** (0.2.3 accepted 3.10).

### Added

- Tests check that the two sides of a joint meet after a linker rotates across
  a cell boundary and that rounding a threefold rotation cannot make it act as
  a mirror when placing methyl hydrogens.

- Every net of [RCSR](http://rcsr.net) by name, including 2D nets such as `hcb` and `sql`. The
  data files are downloaded on first use and kept in a cache directory, which you can change with
  `PORMAKE_CACHE_DIR`. `Database.rcsr_topology_list` lists the names and
  `Database.update_topologies()` fetches newer files. ([#27], [#29]) Of the 4041 nets of RCSR, 14
  have records that contradict themselves; they are rejected with an explanation.
- `Database(rcsr_files=...)`: the data files of RCSR, given as paths or as text, for programs
  that cannot open a connection, such as Python in a web browser. Neither the network nor
  the cache directory is used then.
- `Database.rcsr`: the `RcsrClient` that reads these data for a database.
- `Database(repaired=False)` gives 59 bundled blocks without the atoms that were added to
  them, see [above](#changes-that-affect-existing-scripts).
- `Database.find_topologies([3, 4])` lists the nets for blocks with three and four connection
  points, the simplest first, including those of RCSR. `pormake nets 3 4` and "Find nets for your
  blocks" on the web page do the same. A net with two names, such as `raf` and `raa`, is listed
  once.
- `rank_nets(blocks, linker)` finds 3D nets for finite blocks, 2D nets for a rod, and the net
  `stack()` for a sheet. It builds the best matches and ranks them by strain. For the finite
  blocks of 22 crystals, the net of the crystal comes first in 19 cases and is among the first
  three in all. The command and the web page do the same, also for your own block files. Try
  `pormake nets N16 --linker E14` or `pormake nets Zn-MOF-74 --linker dobdc-ring`.
- `Builder.build` accepts saved `framework.info["permutations"]` directly, without converting the
  list to a dictionary first.
- A [skill for AI agents](skills/pormake/SKILL.md) that tells them how to choose blocks, build with
  this version, and check the result.
- Warnings that say what to do when a block fits its slots poorly, and when `build_by_type` bonds
  nodes of the same type directly to each other because `edge_bbs` has no linker for them. An
  explicit `None` there says that this is intended.
- The option `copies` of `Database.get_topology`, `Topology` and `Topology.from_net`: the number
  of interpenetrating nets. 12 woven nets of RCSR require it, because their records are consistent
  with two numbers, for example `database.get_topo("sql-ww", copies=2)`. In the terminal it is
  `--copies` of `pormake build` and `pormake topology`.
- The `.cgd` syntax that Systre accepts for crystals: synonyms of the keywords, fractions, old and
  short space group symbols, and node labels at both ends of an edge. If a line starts with the
  label of a node, the label must be quoted. If a file lists no edges, PORMAKE connects nearest
  neighbors, as Systre does. If the next-nearest neighbors are nearly as close (within 2 %),
  PORMAKE rejects the file and asks for a list of the edges. Coordination sequences in the file
  are compared with the net.
- 2D nets (layers) and 1D nets (rods) as topologies. `Topology.periodicity` gives the number of
  directions in which a net repeats.
- Orientation of linkers and nodes. MOF-5 on `pcu * 2`, built from blocks that were cut from its
  crystal, agrees with this crystal within 0.03 Å for every atom. The `info` of a framework has
  the new entries `twist_residuals`, `max_twist` and `mean_twist`: how far the dihedral angles are
  from their preferred values.
- Equivalent linkers are oriented in the same way. Where many orientations of a linker are equally
  good, as between single metal atoms, each linker previously took one independently, and the
  structure had no symmetry. Now the symmetry operations of the net relate as many linkers as the
  shape of the linker allows. This also fixes the direction of a linker with two different ends.
  Clusters that fit in several ways follow the symmetry of the net if that does not make the
  structure worse. The idea comes from [#28], which turned the farthest atom of a linker with the
  space group and let a force field choose the angle. Here all atoms count, and no force field is
  needed.

  | Blocks, before they settle | Space group before | Now |
  | --- | --- | --- |
  | `sod`, Zn, 2-methylimidazolate | P1 | I-43m, that of ZIF-8 |
  | `nbo`, Cu, benzene | P1 | Im-3 |
  | `dia`, Zn, benzene | P1 | I4₁/amd |
  | `dia`, Zn, cyanide | P1 | F-43m |
  | `spn`, `N10` and `N16` | P1 | F-43m |
  | `tbo`, `N10` and `N409`, benzene | P-1 | Fm-3 |

  The hydrogen atoms of methyl groups are left out here. The next entry is about them.

  In 87 builds with blocks chosen at random among those that fit, 40 gained symmetry and none lost
  any. The median number of symmetry-independent atoms fell from 212 to 73, and the median strain
  from 3.9 to 3.4.
- Methyl groups follow the symmetry of the structure. Before, each group rotated independently to
  where it has room, so ZIF-8 was P1 with 276 symmetry-independent atoms. Now equivalent groups
  rotate together, and all atoms of ZIF-8 have the space group I-43m of the crystal, with 8
  symmetry-independent atoms. Where a group lies on a twofold axis, which three hydrogen atoms
  cannot have, the largest possible subgroup is kept. Fewer overlaps still come before symmetry.
  No other atom moves. The hydrogen atoms of a group now have equal bond lengths and angles, the
  mean of those in the block.
- `Decomposition.verify()` no longer mistakes a rotated methyl group for a misplaced linker. Its
  hydrogen atoms still count in `max_displacement`, but not in `without_twist` and `movements`.
- `BuildingBlock.find_symmetry` finds the point group that a block has within a tolerance, and
  `BuildingBlock.symmetrized` returns a copy that has it exactly. The option `symmetrize` of
  `Builder.build` and `build_by_type`, also on the web page and as `pormake build --symmetrize`,
  does this for all blocks of a structure, and `info["symmetrized"]` says how far atoms moved. It
  is off by default: of 52 structures, 18 gained symmetry and none lost any, but the strain fell
  in 6 and rose in 9, and structures of known materials did not come closer to their crystals.
- Single-atom nodes for any element, by name: `N_octahedral_Fe`, `N_square_Cu`. There are 15
  coordination geometries with 2 to 12 neighbors. For 46 metals, the bonds are as long as in
  crystals. `pormake.single_atom` makes such nodes with another distance of the connection points.
  The web page offers them under **Single atom of any element**.
- The option `settle` of `Builder.build` and `build_by_type`, on by default, and `--no-settle` of
  `pormake build`: blocks and cell move until the bonds between blocks are distorted as little as
  possible, see [above](#changes-that-affect-existing-scripts). New entries of `info`: `settled`,
  `settled_symmetry` (the space group that was kept), `strain_before`, `strain` and `folded`. A
  warning appears if the bonds are still badly strained afterwards.
- Building blocks for zeolites and zeolitic imidazolate frameworks: tetrahedral atoms as nodes
  (`N_tetrahedral_Zn`, and the same with Al, B, Cd, Co, Ge, P and Si, whose bond lengths come from
  crystals), and the bent linkers `E_oxide`, `E_imidazolate`, `E_2-methylimidazolate`,
  `E_2-nitroimidazolate` and `E_benzimidazolate`.
- Six chelating linkers: each end binds a metal atom through two donor atoms. A crystal with
  `E_oxalate` can take `E_dioxidobenzoquinone`, `E_fluoranilate`, `E_chloranilate`,
  `E_bromanilate` or `E_bipyrimidine` in its place. A warning appears when a chelate is attached
  to the carbon atom of a carboxylate.
- Five nodes with three donor pairs build layers on `hcb`. For example,
  use `N_hexaiminotriphenylene` with `N_bischelate_Ni` on the edges for
  Ni₃(HITP)₂. The web page offers single atoms on edges too.
- Linkers that bind metal atoms through nitrogen, for single-atom nodes: `E_pyrazine`,
  `E_pyrimidine`, `E_bipyridine`, `E_dipyridylethylene`, `E_dipyridylethane`,
  `E_dipyridylacetylene`, `E_dipyridylbenzene` and `E_dichloroimidazolate`, the linker of ZIF-71.
  They come from PORMAKE_v2 by geonho42.
- Missing-linker and missing-cluster defects: `remove_linkers` and `remove_nodes` remove blocks by
  slot, and caps (hydrogen, another element, or a block with one connection point) close the open
  ends of the neighbors. The block `C_water` caps metal atoms at the distance found in crystals,
  and a warning says where hydrogen would make a hydride. With `metal_cap`, ends at metal atoms
  get a different cap from all others in the same call, such as water there and hydrogen
  elsewhere. The command has `--metal-cap` for this, and the web page **Cap at metal atoms**.
  Everything that is not next to a defect stays where it is in the complete structure. `cap_ends`
  and `vacancy` make the single blocks. The command and the web page remove a number or a fraction
  of the linkers or nodes at random, and the same seed reproduces the same selection;
  `draw_linkers` and `draw_nodes` make this selection in Python. Rods and sheets are selected as a
  whole, and only nodes that can be removed together are selected.
- `interpenetrate` places interpenetrating copies of a finished framework where they have the most
  room. `max_interpenetration` says how many copies fit, whether every second one must be inverted
  for that, as on `lon`, and how much room they have. `stack_layers` changes the stacking of a 2D
  framework: eclipsed, inclined, serrated, staggered or with an offset of your own. The command
  has `--interpenetrate`, `--inverted` and `--stacking` for this.
- `pormake.database.net_identity.identify` finds the names of an unnamed net, such as one from
  your own file. It compares all connections, not only the coordination sequences.
- Open ends of building blocks: an `X` that no atom is bonded to in the bond list of the file. The
  block meets its neighbor there without a bond. Nodes and linkers rotate so that open ends meet
  each other, and a warning counts the atoms that are left without a partner.
  `BuildingBlock.open_ends` and `BuildingBlock.anchors` tell where they are,
  `BuildingBlock.from_atoms` makes a block without a file, and `BuildingBlock.write` saves one.
- Three pairs of molecules with hydrogen bonds as linkers: `E_carboxylic_acid_pair`,
  `E_primary_amide_pair` and `E_diaminotriazine_pair`. The hydrogen bonds are not in the bond
  list of the framework or of the CIF file, because simulation programs would take them for
  covalent bonds.
- `info["max_joint_length"]`, the longest bond between two blocks, shows whether the blocks fit
  the net.
- `info["loose_cell"]` shows whether the blocks leave the volume or the shape of the cell
  undetermined.
- The option `mirror` of `Builder.build`. By default a chiral node block without a stereocenter is
  replaced by its mirror image if that fits clearly better, or if the bonds otherwise stay
  strained or atoms overlap. `info["mirrored"]` lists these nodes, and `mirror=False` prevents it.
- The option `gap` of `Builder.build`: the distance between the atoms of neighboring layers
  or rods, 3.4 Å by default.
- A warning if a linker that ends in carbon is bonded to a metal atom, such as `E14` on
  `N_octahedral_Fe`. Cyanide, carbonyl, alkynyl and carbene groups are known to bind there and
  give no warning.
- Warnings about bonds between blocks that are longer than 3.5 Å or unusual for their elements,
  nets that can fold up, and cells
  that are too small for their atoms.
- `maximal_subgroups`, `lower_symmetry` and `to_p1` split node and edge types by removing
  symmetry. They also work in a web browser (Pyodide), as does
  `info["settled_symmetry"]`, because PORMAKE finds the names of space groups without spglib.
- Symmetry classes of edges (negative numbers) as keys of `edge_bbs`, so that different edges
  between the same node types can get different linkers. Keys like `(1, 0)` now mean the same as
  `(0, 1)`; before, only ascending order worked, and a linker given under the reversed key was
  silently ignored.
- Rods and sheets as building blocks: `PeriodicBlock`, `PeriodicBuilder`, and nine blocks cut from
  published crystals of MOF-74, MIL-53 and pillared-layer MOFs. `cut_blocks` cuts others from a
  crystal; units that do not repeat become an ordinary `BuildingBlock`. Rods without a
  stereocenter may be mirrored; `info["mirrored"]` says where, and the option `mirror=False`
  prevents it. Linkers turn to avoid overlap. Where the joints leave rings free to turn, the
  builder tries rotating them together as well as keeping their individual orientations. This
  gives the rings between the sheets of YAYPAR room in the measured cell. If no arrangement fits
  well, the builder also tries swapping matching ends and letting bent linkers rotate with the
  cell.
- `find_doubts(framework)` says in words what is suspicious about a structure, the same as the
  warnings. When it finds an overlap, it names the closest pair and says whether they can form
  a hydrogen bond. For `Builder`, `info["doubts"]` has everything but the measured overlaps.
- `Framework`, `Decomposition`, `draw_linkers`, `draw_nodes` and `find_doubts` can be imported
  from `pormake` itself, and the Python code that the web page writes does so. The longer import
  paths still work.
- Bonds between rods, sheets and linkers have the length that belongs to their two elements. A
  pyridine ring is 2.08 Å from the zinc atoms of `Zn2-bdc2`, like dabco in the crystal, and carbon
  is 1.80 Å from the phosphorus atoms of a rod. `info["max_joint_length"]` gives the longest of
  these bonds, as for `Builder`, and a warning names the elements if a length is unusual. The ring
  of MOF-74, whose two ends look alike, is oriented correctly for all metals.
- `PeriodicBuilder` builds on a supercell of the net if rods or sheets only fit when neighbors
  have different orientations, as in many crystals. SBMOF-1 now comes out with bonds that are bent
  by 3° instead of 25°, and rods that alternate like the squares of a chessboard are no longer
  rejected. `info["supercell"]` gives the repeat counts, and `max_enlarged_atoms=0` keeps the cell
  of the net, as for `Builder`.
- A build with one of the bundled rods and the linker of its crystal takes less than 2 s in the
  median, and less than 8 s for nine out of ten builds, on one core of a laptop and including the
  search in supercells (535 builds).
- `seconds=` for `PeriodicBuilder.build`, `build_by_type` and `build_all`: the search
  gives up after this time with a `PeriodicBuildError`.
- Longer rods, larger sheets and defects in them. A 2D net that is repeated across its layers,
  such as `sql * (2, 1, 3)`, has one layer for each period of the rods, so every linker has a slot
  of its own; a chain does the same for sheets along `a` and `b`. `remove_linkers`,
  `remove_nodes`, `cap_ends`, `vacancy` and `draw_linkers` work there as they do for other
  frameworks, and so do the command and the web page. A rod or sheet is always taken out as a
  whole. A supercell gives the same crystal as the smallest cell, which was not always found
  before.
- Rods and sheets combined with finite blocks, and rods in several directions. On a 2D net or a
  chain, `PeriodicBuilder` accepts finite blocks on some of the nodes, for example linkers with
  three or four connection points between rods. On a 3D net, a rod occupies a whole strand of
  nodes and edges, so MOF-74 can be built on `etb` and MIL-53 on `sra`. `find_strands` lists the
  strands of a net. Defects and supercells of the net work there, too. Blocks that do not fit are
  refused, and the error names the joint that is farthest from closing. The web page does all of
  this: it offers the strands of a net, and only blocks whose connection points can match.
- 1,690 rods and 403 sheets from crystals of CoRE MOF 2019, called `R1`, `S1` and so on. Each
  comes from a crystal that PORMAKE has rebuilt from its blocks, and names it. Its bonds have
  types, so that the CIF file tells aromatic rings and carboxylates from single bonds.
  `find_periodic_blocks` finds them by their elements, connection points, net or linker; the
  command `pormake topology` and the page list those that fit on a net, and `decompose` recognizes
  them in crystals. Not every net and linker from these crystals fit together. Of the 714 pairs
  tried, the 471 without any doubt are listed in `combinations`. Blocks with a listed combination
  for the net or linker that you ask for come first. Rules check every block for impossible atoms,
  such as one atom listed at two positions or carbon without its hydrogen. Some numbers are
  missing, because wrong blocks were removed; loading one says why. Where rods differ only in
  hydrogen atoms, `hydrogen` and `twins` of an entry say which one is complete, and `source` names
  the crystal of every block.
- `Database.get_bb` loads the bundled rods, sheets and their linkers by name, and rods and
  sheets from the folder of your own blocks.
- `BuildingBlock` has `periodicity`, `lattice` and `transformed`, as `PeriodicBlock` does, so code
  for both does not need to check the kind of a block.
- 2D nets can be expanded into supercells with two numbers, `hcb * (2, 1)`, and chains with one,
  `chain * (2,)`.
- `PeriodicBuilder.build_all` returns up to 48 arrangements of the same rods or sheets. Those
  without overlapping atoms come first, then those that fit best. Arrangements whose bonds were
  bent on purpose to make room come after all that fit equally well without that.
- Rounding errors do not decide between arrangements that fit equally well, so
  `PeriodicBuilder` returns the same ones in the same order on every platform.
- `info["min_contact"]`, the closest contact between atoms relative to the sum of their van der
  Waals radii. Atoms in the same block do not count, but those in its periodic images do, and so
  do two caps that replace one block. A measured value below about 0.75 indicates an overlap.
- A connection point of a finite building block can hold all bonds to one neighbor.
  `BuildingBlock.holders` lists the atoms at each point. XYZ files with `pormake=joint-bonds` list
  every bond to that point. `Builder` pairs the atoms, settles the blocks and writes all bonds to
  the CIF file. A chelating oxalate with two neighbors is a linker, as is a triazolate linker in
  MFU-4.
- `pormake.decompose` takes the CIF file of a crystal apart into building blocks and their net,
  and accounts for every other atom in it: guests, ions, disorder, missing hydrogen. `verify` puts
  the blocks back into the crystal, follows the edges of the net from bond to bond, and rebuilds
  the crystal from both, on its own net and on the ideal one, which is generated from the
  connectivity alone if RCSR does not have it; `replace` replaces blocks, `nets` names the net
  under five conventions, including the points of extension that are commonly used for frameworks
  with rods, and `write` saves everything. Rods, sheets, frameworks without metal atoms,
  interpenetrating frameworks and, as an option, hydrogen-bonded frameworks are supported. For a
  disordered crystal it takes the arrangement that agrees with the occupancies, and it rejects an
  ambiguous framework by default. With `ambiguous="accept"` it can try to keep a linker intact
  when the first choice leaves only molecules. It reports the ambiguity and any difference in
  composition. Of arrangements that agree equally well, it takes one with the highest symmetry:
  ZIF-8 has the space group I23 with one position of each methyl group, not P1.
  Atoms whose occupancy is above 1 in the file are named and count as 1. An example is the oxygen
  atom O5 with 1.8 in the crystal of UiO-66 that the tests read.
  `parts.net.blocks_by_type` gives a net and the units for its types, ready for `build_by_type` of
  `Builder`, or of `PeriodicBuilder` for rods and sheets. Tests compare the nets and units of 35
  crystals with the publications. The web page does the same under "Crystal to blocks", where a
  crystal can also be cut by hand. It works in a web browser (Pyodide), too.
- Phosphates, dense oxides and other frameworks whose metal atoms are joined through single atoms
  in every direction can be taken apart, too. Every metal atom becomes a unit of its own, and
  whole ligands can be replaced by others of about the same size.
- `build`, `replace` and `verify` of a decomposed crystal work for all rods and sheets, whatever
  connects them and in whichever directions they run. Of 410 such crystals of CoRE MOF 2019 that
  were not used in the development, 407 are built with the right bonds, and 378 with all atoms but
  hydrogen within 0.5 Å. `verify` begins with nothing but the bonds between the blocks, and says
  so if it had to start from the atomic positions in the crystal (`Check.start`), as does the web
  page. A structure whose cell differs by more than 12 % does not count as the crystal.
- `Decomposition.replace(...).build()` changes the crystal itself. All interpenetrating nets and
  layers are kept, each unit that stays keeps its shape and its orientation, and nothing moves
  unless a new block pushes or pulls it. A new block is oriented like the one that it replaces,
  and mirrored where that one was. With the linker of UiO-67 in UiO-66, the cell is 26.84 Å long,
  compared with 26.83 Å in the published crystal. Where a new linker does not fit like the old
  one, other orientations of it are tried. Rounding errors, which differ between computers, do not
  affect the result. `framework=0` builds one of several nets alone, `net="ideal"` uses the ideal
  geometry of the net, named or not, and `info["units"]` names the unit for every slot. Linkers in
  chains and in layers of rods can be replaced as well.
- `Decomposition.rank_blocks("linker1")` finds the blocks that fit in the place of a unit of a
  crystal. It measures how far the directions of their bonds deviate from those of the unit,
  builds the best 20 in the crystal and sorts them by strain; your own blocks can be compared in
  the same way. `Design.rank_blocks` does this after other replacements, and
  `rank_blocks_in_steps` yields what is known after each build. The web page does the same with
  "Find the best" next to a unit.
- Defects and supercells in finished frameworks: crystals that were built from their parts, stacked
  layers, interpenetrating nets, and structures whose atoms were relaxed. `make_supercell` repeats
  the cell, `draw_blocks` chooses blocks at random by their names, such as `linker1`, and
  `remove_blocks` takes them out and puts caps on the ends. No other atom moves. For UiO-66, MOF-5,
  HKUST-1 and MIL-53, the result is what the builders give for the same missing blocks on the same
  net. With rods, a build on a larger net and `make_supercell` can choose other cell vectors, and
  then the missing blocks form another pattern. The web page has this under **Crystal to blocks**,
  as **Larger cell and defects**.
- `pormake.Library` decomposes many CIF files, with limits on time and memory for each, and
  collects their distinct blocks. Files that were processed by a different version of PORMAKE are
  processed again when they are added. `Library.merge` combines libraries that several programs
  have filled at the same time.
- The command `pormake` with `build` and `topology`, and `pormake web`, a web page that runs on
  your own computer and needs no other package. Both build with rods and sheets, too: the page
  shows every arrangement that was found, and the command chooses one with `--arrangement` and
  `--mirror`. Programs that call the addresses of the page under `/api/` must send the header
  `X-Pormake: 1`.
- The 3D view of this page renders nets, blocks and structures realistically: solid spheres and
  bonds with measured colors of metals, soft shadows and reflections, and path tracing as soon as
  the view stops moving. Blocks on the faces of the cell are drawn whole, hydrogen bonds as dashed
  lines, and layers or nets can each have a color of their own. While it moves, its resolution
  adapts to the speed of the computer. A click finds atoms and bonds up to 12 pixels away, and the
  line around what is selected is wide enough for large crystals. You can choose the style,
  material and light, see coordination polyhedra, the pore surface and the largest sphere that
  fits, fly through the pores, measure distances and angles, and save pictures up to 4K (PNG), a
  video of a full rotation (MP4) and a 3D model for Blender or a phone (GLB). It requires a
  browser with WebGL2 and was tested in Chrome, in Firefox and in WebKit, the engine of Safari.
  Where path tracing is not possible, the image at rest is the same as in motion, and the page
  says so.
- `Topology.from_net` builds a topology from a description that is not in a file, and
  `Topology.get_edge_ends` tells which nodes an edge joins.
- `Framework.bond_images`: the periodic image of the second atom of each bond, as a cell offset.
  It stays correct when you edit `atoms` or `bonds`, for example when you copy relaxed coordinates
  back into a framework and write it with `write_cif`.
- `Framework.atom_slots` says which slot of the net each atom belongs to, also after atoms were
  relaxed or reordered, and for stacked layers and interpenetrating nets.
- `info["before_settling"]` holds the scaled net and the placed blocks from before they settled.
  Together with `info["located_bbs"]` and the atoms, it gives all steps of a build in the same
  coordinate frame.
- `Locator.calculate_rmsds` compares many blocks with one or many local structures. The
  numbers are those of `calculate_rmsd`, and it is 4 to 11 times faster for three or more
  connection points. The command and the web page use it.
- Other web pages can use the 3D view: `Viewer` shows scenes with moving parts, `Painter` renders
  images without a view, and `destroy` frees all resources. The
  [Handbook](./docs/handbook/architecture.md#the-3d-view-for-other-pages) says what they can rely
  on. `onDraw` is called when there is a new image to copy, and every drawn bond names its two
  atoms. If the browser loses the WebGL context, a view recovers with a new `canvas`.
  `look({ offset })` keeps the model at any position in the view while the user rotates it,
  `allow` leaves the wheel, two fingers or double clicks to the page, `onZoom` lets the page limit
  the zoom, and `shareTable` puts two views on top of each other on the same ground plane. With
  `light({ center, radius })` a page can give one crystal in a row the full detail of the shadows
  while the camera can still show the whole row.
- `pm.log.start_file_log` and `pm.log.stop_file_log`.
- A test of MIL-47-V checks that moving the origin of a rod leaves the
  crystal image of its first atom and the bonds across periods intact.
- PORMAKE is tested on Windows. The files that it writes are the same on every system, to the
  last byte, and files of yours with letters such as `é` or `Å` are read correctly there.
- Type information for type checkers (`py.typed`). All functions for nets, building blocks
  and the database are annotated, and basedpyright checks that this is right.
- A [Handbook](./docs/handbook/index.md) for contributors and
  [records of the main decisions](./docs/adr/index.md).
- Documented per-slot linker assignment for edges in the examples: edge slots that
  share an edge type are not locked together, so individual edge slots can be
  given different linkers. ([#57])
- `CITATION.cff` and a section in the README say how to cite PORMAKE.
- [What PORMAKE can do, and why](./docs/features.md): every function under the question
  that it answers. The README is one page now, and its examples are in
  [docs/examples.md](./docs/examples.md).

### Changed

- On the extracted net of a layer of finite blocks, `verify()` now lets
  the blocks shift and turn to fit their bonds in the measured cell.
  In the [two test layers](docs/handbook/verification.md), the largest
  displacement of a heavy atom fell from over 1 Å to below 0.1 Å.
  The method uses no measured orientations. Direct rebuilding with
  `parts.build()` is unchanged.

- When copies of a stepped linker have their ends numbered in opposite
  directions, the search for symmetric arrangements now uses the atoms
  of the linker to correct a poor fit of the two ends. In a doubled layer
  of `sql` with `N17` and `E6`, a change of atom order could move a heavy
  atom by more than 2 Å in the rebuilt structure.

- When inferring bonds, PORMAKE now names a short metal–carbon contact
  it omitted when a metal may coordinate both ends of a short C–C bond.
  Check the two carbon sites against the original structure. The warning
  leaves the inferred bonds unchanged.

- The search for linkers between parallel blocks now stops exploring a
  division of the connection points as soon as one end cannot fit.
  Orientations just inside and outside the distance tolerance no longer
  share the same cached result.

- The independent CIF check now reads files with a `data_` line inside
  a multiline text field. It rejects incomplete loop rows even with
  versions of pymatgen that silently omit the last values.

- `decompose` refuses a CIF file that gives a negative occupancy and names the
  site. It went on without the atom before, and only the summary said so.

- A bond type outside ASCII, such as `σ`, is refused. Other programs read it
  from the CIF file as an empty string.

- The [seventh assessment](tests/data/samples/README.md#seventh-assessment-results)
  of 1.0.0 passed. Six of 757 new MOFs had a serious defect, five of them when
  `build_by_type` joined the blocks of a crystal again. These are not corrected yet:
  such a build can stop with `SVD did not converge` or `has no CIF symmetry code`,
  or place atoms too close together. `parts.build()`, which keeps the bonds of the crystal,
  had none of these problems in this sample.

- The [sixth assessment](docs/handbook/stable.md#the-sixth-sample) of 1.0.0
  recorded six serious defects among 950 new MOFs and none among 58 COFs.
  The adjusted MOF accuracy gap was 7.53 percentage points. The crystal
  command and the release check now reject reuse of this sample as new evidence.

- The [fifth assessment](tests/data/samples/README.md#the-fifth-sample)
  of 1.0.0 found three serious defects among 950 unseen MOFs and 89 COFs.
  The adjusted MOF accuracy gap was 12.26 percentage points. The crystal
  command and the release check now reject reuse of this sample as new evidence.

- `parts.net.blocks_by_type` also works on unnamed nets, with different units on one type of a
  known net, and with finite nodes between parallel rods or sheets. `is_own` tells when it uses
  the crystal's net. Linkers can have negative edge classes or their own two-connected nodes. The
  web page does the same. `Topology.write_cgd` keeps types in a comment, and `parts.write`
  includes the file names for a build by type in the JSON.

- The modules are now in folders by what they do, for example `pormake.nets.topology` and
  `pormake.assembly.builder`. Scripts for 0.2 need not change their imports: all import paths of
  version 0.2.3, such as `pormake.topology` and `pormake.utils`, still work, also for pickled
  objects. Only type checkers and editors no longer find the old paths; use the new ones there, or
  the names in `pormake` itself.
- The edges of a net are computed from its symmetry and checked against the published
  coordination numbers and sequences. Before, they were guessed from distances.
- A build writes one line about its result to the log. The individual steps are debug messages.
- `pm.log.disable_print()` hides progress messages. Warnings and errors stay visible.
- CIF files of nets list every edge once.
- Topologies are read from their files every time, which is fast enough now. PORMAKE
  neither reads nor writes `.pickle` files. A `Topology` that you pickled yourself with 0.2
  can still be loaded; its attribute `net` is `None`.
- The scaler uses its own gradient in double precision. Cell lengths can differ in
  the last digits.
- A build gives the same structure on every platform, however the blocks are oriented in their
  files. This includes Python in a web browser (Pyodide), where the default integers of NumPy have
  32 bits. Of 420 nets, ten differed between the oldest and the newest supported packages. Rounding
  chose there between equally short cell vectors, equal sides of a linker or equally good motions.
  A fixed order does that now. Two are left on which the blocks do not fit at all.
- Differences of 1e-5 Å in the scaled net, as they occur between computers, no longer decide which
  arrangement of linkers is chosen in crowded structures. Of 90 random structures, 5 changed with
  them before, and none does now. One very crowded structure is known that still does.
- Which positions of a net are equivalent follows from the net and the blocks on it, not from the
  file it came from. A net without a space group, such as one that another program wrote, leads to
  the same structure as the net of RCSR more often: for 20 instead of 14 of 24 structures on well
  known nets.
- `Locator.locate` is more than three times faster. With `settle=False`, the median time of a
  build is the same as before for the 58 structures above (0.20 s; 0.21 s with 0.2.3), but builds
  with overlapping atoms take up to 2.5 s instead of 0.6 s, because more arrangements are
  compared. Settling adds 0.4 s in the median of 110 random structures, less than 3 s for nine out
  of ten of them, and 16 s for the slowest, which has 9240 atoms. Structures on `mtn`, the net of
  MIL-101, with 4,700 to 12,800 atoms take 10 to 13 s without settling. The largest nets of
  the database take minutes, `mtn-e-a` with its 4,896 slots about six.
- `Database.serialize()` does nothing but show a `DeprecationWarning`.
- The logger is called `pormake`; it was `unique_logger`.
- `NeighborList` is created from given connections, not from atoms and a method name. Its methods
  `distance_based_build` and `nearest_two_based_build` are gone.
- `Topology.describe` prints to the present `sys.stdout`, so that `contextlib.redirect_stdout`
  catches its text. Before, it kept the one from when PORMAKE was imported.
- The wheel is smaller, and neither figures nor documents are in the source archive.
- Lower bounds of the dependencies: `numpy>=1.26` and `scipy>=1.11.2` are now listed
  because PORMAKE imports them directly.

### Fixed

- Listing a bond between crossing rods in the opposite direction could
  change the coordination number or split identical units into separate
  families. The decomposer now uses the periods of both rods to identify
  a joint and keeps the original bonds at the crossing.

- When the unit cell collapses, `Builder` and `find_doubts` now warn that atoms may overlap
  and report unusually short or long bonds between blocks. The structure remains unusable.
  In this case, zero in `info["min_contact"]` means the contact search was skipped.

- `Decomposition.verify()` can now rebuild a layer of rods and compare it
  with the crystal. It reports that it started from the positions of the
  blocks and the cell in the plane. The search determines the turns of
  the blocks independently. The conclusion mentions this starting point even
  when another framework has the largest displacement.

- Settling could run out of memory while checking whether two nets passed
  through each other, especially in a skew cell. The check now examines
  periodic images and pairs of strands in batches.

- `decompose` could group clusters with different metal–metal bonds. Rebuilding
  could then drop or add bonds, or raise `KeyError` when copying bond labels.
  Such clusters now have separate [unit families](docs/handbook/domain.md#taking-a-crystal-apart).
  If a known net has only one type for them, `blocks_by_type` uses the crystal's
  own net. Rods and sheets also keep the bond images of the crystal in memory
  and use them when warning about long bonds. `PeriodicBlock.from_atoms` accepts
  these translations as `bond_images`. Unit names could swap when atom ordering
  changed the last digits of a size calculation. Ties now take the metal
  groups and individual bonds into account. The two conformations of the rods
  in MIL-68-In keep their names `node1a` and `node1b` because their bonds
  match across periods.

- The [Handbook](tests/data/samples/README.md#known-crystals-for-regression-checks) incorrectly
  said the development sample included files from `disorder_360`. The source
  correction leaves the recorded accuracy differences unchanged.

- Selecting a disorder group could separate a short C–N pair within it.
  The reader now keeps the pair when both sites share the same partial
  occupancy and symmetry operation and the whole group was selected.

- The independent crystal check recognizes the diagonal through oxygen
  in a [complete carboxylate bridge](docs/handbook/verification.md#independent-checks-on-crystal-structures).

- A discarded or unusually close carbon could hide an oxygen donor on a
  different carbon. When inferring bonds, the reader keeps the supported
  metal–oxygen bond and warns about the competing contact. See the
  [distance rules](docs/handbook/numerics.md).

- Rebuilding by type could swap the numbers of two linkers between parallel rods.
  A crystal net with different linker families and no direct edges now keeps the
  number per edge and period. `Topology.write_cgd` saves the optional
  `NetDescription.linker_counts` in a `PORMAKE_LINKERS` comment.

- The independent crystal check no longer reports a fifth Ge–O contact as impossible
  when it closes a five-membered ring with the [geometry of FJ-19](docs/handbook/verification.md#independent-checks-on-crystal-structures).

- Building a net with nearly repeating nodes could raise an `IndexError`.
  The symmetry search now keeps only shifts and turns that still map the
  slots onto one another when combined.
- `decompose` keeps nitriles with their rings and acetylides intact near
  split metal sites. It also keeps the triangular faces of disordered
  boron cages and their attached hydrogens. Excess neighbors outside
  a cage are reported even when one of the atoms is boron.
- The independent crystal check now recognizes competing sites around
  oxygen and overlapping water molecules when checking omitted atoms.
- The stability check for deliberate errors now waits for a complete test name.
  Reading a name while the worker was writing it could stop the measurement.
- `pormake nets` and the web search now label the count of symmetry edge classes.
  `pormake topology` counts pairs of node types. The numbers and search order are unchanged.
- Piping `pormake` into a command that stops reading early, such as `head`, no longer
  prints a Python traceback.
- The examples now explain that `min_contact` excludes bonded pairs and the two ends
  of a bond angle. The calculation is unchanged.
- `find_doubts` now names overlapping hydrogen atoms inside a rigid block
  when their separation is shorter than the bond in H₂. The fit between
  blocks and `min_contact` are unchanged.
- `decompose` distinguishes split sites of chlorine, bromine and iodine
  from bonded pairs. It no longer joins neighboring bromides around zinc
  or adds bonds across long iodine contacts in disordered crystals.
- `decompose` keeps both bonds when a metal lies over a pair of bonded donors
  of the same element within ordinary bonding range. It also checks for overlapping
  carbon sites when two sides of a triangle are shorter than a triple bond.
- The crystal stability check distinguishes short metal–carbon contacts across
  a donor from missing bonds at a saturated carbon or in an O–C–C–O chelate.
- `decompose` no longer infers a direct metal–phosphorus bond across the
  oxygen of a phosphate or phosphonate. This removes four extra Ba–P bonds
  from the rebuilt structure of CEBDOD.
- A nonfinite partial charge in an XYZ block now gives the file name and line
  before the build starts. Writing such a block leaves the old file intact.
- `decompose` keeps the bond types of the input in extracted blocks and when rebuilding
  the crystal. Previously even aromatic rings came back with only single bonds. A new
  bond between blocks takes the type both ends specify, or a single bond if they disagree.
- `decompose(..., hydrogen="add")` uses the shape of the whole benzene ring
  when two long bonds meet at a narrow angle. It now adds 48 hydrogen atoms
  to the twelve terephthalate rings in UFENAW instead of 56.
- `decompose` refuses damaged rows in CIF atom and typed bond tables and invalid cell values
  or coordinates that could change the structure or stop the calculation.
  A malformed occupancy such as `nan` now names the offending atom in an error.
  Missing occupancies still count as full.
- A bond type containing a NUL character can no longer corrupt a CIF or XYZ file.
- `Topology.update_properties()` now identifies edges that point to a missing
  node or list the same direction twice at a node joined to its own image.
  Scaling such a net could lose one of the two connections.
- The functions that draw blocks refuse unknown slot numbers, and `find_strands` refuses
  unknown node types. Invalid positions and neighbor cutoffs are rejected before use.
- The example in `help(interpenetrate)` now selects a copy with
  `info["packing"]["copy_of_atom"]`. Atoms of a copy can occur in several
  places in the list. Atom and bond numbers are unchanged.
- `PeriodicBuilder` refuses strings such as `mirror="false"`. When a rod fails to fit,
  it reports the problem in the cell supplied by the caller. A sheet needs exactly
  one connection point per bond of the layer.

- Damaged files of building blocks are refused with the number of the wrong line. Before, a file
  with fewer atoms than its first line says was read without a word, and other slips ended in
  errors of Python such as `KeyError`. A block without atoms or a bond with an index that no atom
  has is refused as well, and so is a block with an atom more than 20 Å away from all others, which
  filled the memory during a build. A bond that is much too long, and a bond type that CIF files do not have, give a
  warning. The web page shows such warnings when you add a file.
- `remove_blocks` can now cap sites left open by an earlier call with `cap=None`.
  Caps on a missing rod or sheet change together across all its periods.
  A request to cap an open site whose bonds are unknown now raises an error.
- `cut_blocks` uses the same upper distance limits for metal pairs as `decompose`.
  This keeps nearby manganese atoms separate in ATIBUA. Rods and sheets keep
  the uncut bonds when the blocks are made.
- The documentation of `Topology.periodicity` explains how to declare a chain
  in a three-dimensional CGD cell with `PERIODICITY 1`.
- `utils.bound_values` moved whole numbers on the upper boundary to 0, the opposite side.
- `decompose` no longer bonds two metal ions that only share an oxygen, nitrogen or fluorine atom,
  such as Na–Na at 3.4 Å or Mg–Mg at 3.1 Å. The chain of Mg-MOF-74 gets the net `hcb` by this,
  where a layer without a name was found before. Short bonds, as in Mo(V) dimers, stay.
- `decompose` keeps both metal–carbon bonds when a metal binds the face of a ring or the
  side of an alkyne. It distinguishes split oxygen sites from dioxygen and water, rules out
  impossible metal–oxygen contacts while preserving short terminal oxo bonds, and
  keeps hydrides beside disordered solvent. A shared proton no longer makes a peroxide
  look like water.
  It warns about oxygen pairs still closer than 1.2 Å. Files that list
  incompatible positions at full occupancy can now raise
  `DecompositionError`. Check the named sites before using `ambiguous="accept"`.
- On a layer with six equally near neighbors, roundoff could exchange
  linker slots or make `PeriodicBuilder` choose a more bent arrangement of
  rods. The same input now keeps the order of the inferred edges.
- Equivalent atoms could exchange numbers on different computers, including
  the methyl hydrogens in ZIF-8. Rebuilding MOF-177-NH2 could also select
  different positions for eight zinc atoms at half occupancy.
- `PeriodicBuilder` could cancel opposite rod periods while choosing the first bonds. It now also
  matches all bonds of a finite block to rods together when choosing them one at a time fails.
  Copies can sit at different heights, and a mixed layer can double along one or both axes.
  `max_enlarged_atoms=0` keeps one cell. `mirror=False` also preserves the handedness of each
  finite block.
- CIF files of some rods, such as R417 on `sql`, showed the mirror image, because `PeriodicBuilder`
  returned left-handed cell vectors.
- `Builder` can pair two bonds from one atom with two different atoms even
  when that requires reversing a linker.
- Building by type could turn a linker around or exchange arms of a node
  without warning. Blocks cut from a crystal now keep the partners at each
  connection point in the XYZ comment. The builder uses them to choose
  between orientations that fit about equally well, including in larger
  cells and nets with rods or sheets. Blocks with different records stay
  distinct. The log and `find_doubts` compare the bonds made after removals
  with the partner elements of all copies of a unit. They also name joints
  with more or fewer bonds than at the cut. Exchanging positions
  around the same atom can leave these counts unchanged. To keep every bond
  of the original crystal, use `parts.build()`.
- 40 bundled nets that could not be loaded, for example `ddy`, `roa` and `tcb`. Two of
  them, `llw-z` and `mhq`, had wrong coordinates in their files. ([#27])
- CIF files lost bonds when two atoms were bonded through several cell boundaries, as
  in small cells, and could not hold bonds longer than 6 Å.
- `Framework.wrap`, and so every build, moved atoms near a face of the cell onto it, which changed
  bond lengths by up to 0.15 Å in large cells.
- `Topology.write_cif` failed for supercells, and for nets with more types than there
  are chemical elements.
- Importing PORMAKE no longer fails in a directory that is not writable.
- Bonds that 81 building blocks listed twice appeared twice in CIF files. The same happened for
  your own blocks if a program had written each bond from both of its atoms. A block now holds
  every bond once, and a bond listed with two different types is refused.
- A block with a bond of an atom to itself was accepted, and every structure had this bond with a
  length of zero. Such a block is refused now. `LocalStructure.write_cif` wrote one for the center.
- `utils.write_molecule_cif` and `utils.write_building_block_xyz` refuse what they could only write
  into a wrong file: a bond of an atom that does not exist, of an atom to itself or with two types, a
  bond type of several words, an atom without a position, and a comment of several lines.
- A bond type with a special character, such as `#`, made CIF files that no program could read. It
  is now written in quotes.
- `BuildingBlock` raises `TypeError` for an invalid `has_metal`.
- `MOFDecomposer.connecting_bonds` failed when it was read first.
- `Builder` no longer fails with `LinAlgError: Eigenvalues did not converge` for bent linkers in
  nets where the neighbors of a node coincide when each block is placed at the mean of its
  neighbors, as in `llw-z`, or `qba` and `qbb` of RCSR.
- `format_cgd` now says which net lacks a cell or the end points of its edges, as many nets of
  RCSR do. It failed with a `TypeError` that did not tell why.
- The decomposer recognizes units whatever the order of their atoms. The cluster of UiO-66 was not
  recognized for one in eight orders of its atoms, because the comparison gave up. It takes 0.3 ms
  now instead of 100 ms.
- `read_building_block_xyz` is spelled correctly. The old name
  `read_budiling_block_xyz` still works.
- A net with a node that has one neighbor stopped the build with "SVD did not converge". The
  error now names the node and says what to do: such an end belongs to the block of its neighbor.
- Blocks without defined directions, because connection points or bonded atoms lie at the same
  position or a coordinate is not a finite number, stopped the build with "Eigenvalues did not
  converge" or "matrix contains invalid numeric entries". The error now names the block and the
  atoms. The page refuses files with such blocks when they are uploaded.
- `Locator` failed for nodes with three connection points if `max_n_slices` was 1 or 2, and for
  those with four if it was 1, because no trial orientation was left. The same happened in
  `Builder.build` with such an `accuracy` when the locator chose the orientation. One orientation
  is always tried now, and numbers below 1 are refused with a message that says why.
- An argument of the wrong kind stopped with an `AttributeError` from inside the package, for example
  the name of a building block or net in place of the object, as in `{0: "N16"}`. The error now says
  what is needed and how to get it.
- `Topology.write_cif` wrote a useless file for a `scale` of zero, below zero or `nan`. It refuses
  such a value now.
- `Topology.get_edge_length` says so if the slot is a node. Before, it stopped with "too many values
  to unpack".
- `utils.covalent_neighbor_list` still returned the bonds of an atom in `neglected_species` or
  `neglected_indices` if it was within the radius of the other atom alone, as connection points are.
- `Scaler` refuses a `length_weight` below zero, `nan` and infinity. Such a number ended in an error of
  SciPy, or in a structure without a meaning.
- The comments of a CIF file show the type of an edge as `(0, 1)` and no longer as
  `(np.int64(0), np.int64(1))`.
- `write_cif` stopped with an `IndexError` if atoms had been removed from a framework but not their
  bonds, and wrote files that no program can read if an atom had no position or the cell no volume.
  It now raises a `ValueError` that names the bond or atom and says what to do. A negative number
  of an atom in `bonds` is refused as well; before, it counted from the end.

### Removed

- `pormake.experimental.decomposer`, the older decomposer. `pormake.decompose` also finds the net,
  handles rods and disorder, and can check its result by rebuilding the crystal with `verify`.
  Importing the old module fails with a message that says so. In a script:

  | Before | Now |
  | --- | --- |
  | `d = MOFDecomposer(cif="a.cif")` | `parts = pormake.decompose("a.cif")` |
  | `d.cleanup()` | Not needed: solvent is set aside, and interpenetrating frameworks are `parts.frameworks` |
  | `d.building_blocks`, a list of `ase.Atoms` with every copy | `[unit.block.atoms for unit in parts.units]`, one of each kind; `unit.count` copies |
  | `hash_atoms(atoms)` to find equal blocks | Not needed: equal blocks are one unit |
  | `estimate_atoms_dimension(atoms)` | `unit.is_periodic` for rods and sheets |

- The dependency on networkx, which only the older decomposer used. With this and the next two
  points, a new environment contains 14 packages instead of 45, and 193 MB instead of 568 MB
  (Python 3.12 on macOS); a web browser (Pyodide) loads 30 MB.
- The dependency on JAX.
- The dependency on pymatgen, which was used only for the symmetry operations of the space groups.
  They are now in a table of the package, in the same order, so all nets are the same to the last
  digit. If your own script imports pymatgen or spglib, which came with it, install it yourself.
  ([#36])
- The extra `pormake[web]` with Streamlit. The web page is part of the package.
- `pillow` and `soupsieve` as direct dependencies; PORMAKE does not import them.

### Corrected building blocks

Atoms keep their index in every block. Where atoms were added, they come after
all other atoms. A block can be in more than one row. The names of the three large groups
are below the table.

| Blocks | What changed |
| --- | --- |
| 570, among them `N409` and `N419` | Position of the connection points |
| `E6`, `E26`, `E42` | Double bonds between carbon atoms outside rings |
| `E76`, `E116`, `N28`, `N353`, `N565` | Single bonds of ethers, methyl groups, triarylmethyl radicals and methoxides |
| `E94`, `E122`, `E161`, `E174`, `N468`, `N488` | Carbonyls and the adjacent single bonds in rings |
| `E213`, `N57`, `N82`, `N207`, `N718` | Aromatic rings and conjugated bridges |
| `N149`, `N156`, `N286`, `N684` | Bond types of carboxylates according to which oxygen atoms bind metals |
| `N217`, `N232`, `N237`, `N283`, `N341`, `N352`, `N383`, `N422`, `N586`, `N587`, `N599`, `N655`, `N671`, `N712` | Single C–OH and double C=O bonds in acids |
| `N78`, `N370` | Delocalized nitrite bonds and single O–O bonds, respectively |
| `N409` | The copper paddlewheel is now an exact square. No atom moved by more than 0.1 Å. HKUST-1 now has the space group Fm-3m of the crystal; with the paddlewheel as it was cut from a crystal, it had Pa-3 |
| 58, among them `E14`, `E34`, `E41` and `N10` | Bond lengths and connection points of drawn blocks |
| 81 | Repeated bonds removed from the list; no atom moved |
| `N514` | Position of the connection points, recovered from the symmetry of the molecule |
| `N484`, `N565`, `N684` | Wrong bonds removed between atoms that are only close to each other |
| `N21`, `N77`, `N138`, `N248`, `N261`, `N289`, `N309`, `N323`, `N428`, `N442`, `N476`, `N510`, `N518`, `N550`, `N619`, `N634`, `N648`, `N659` | The same between metal ions that only share an oxygen, nitrogen or fluorine atom |
| `E97`, `N367`, `N468`, `N471`, `N498`, `N662` | Geometry of disordered molecules relaxed |
| `E115`, `E116`, `E170`, `E213`, `E229`, `N403` | Missing hydrogen atoms added, so the composition changes |
| `E76`, `E111`, `E119`, `E225`, `N99`, `N190` | A hydrogen atom added to every CH₂ or CH₃ group that lacked one, and those that were there put in their right place. Wrong bond types corrected |
| `E109`, `E146`, `N500`, `N634` | Hydrogen atoms added on nitrogen |
| `N9`, `N17`, `N22`, `N30`, `N127`, `N134`, `N171`, `N183`, `N286`, `N342`, `N354`, `N379`, `N400`, `N421`, `N475`, `N572`, `N576`, `N581`, `N642`, `N656`, `N659`, `N674`, `N684`, `N689` | Hydrogen atoms added on water at one metal atom |
| `N45`, `N138`, `N390` | The same, on water between two metal atoms |
| `N33`, `N104`, `N419`, `N423`, `N490`, `N510`, `N590`, `N635`, `N651`, `N663` | Hydrogen atoms added on hydroxide between three metal atoms |
| `N132`, `N373` | Both kinds, water and hydroxide |
| `N301`, `N655` | Hydrogen atoms added on methanol, and on two carboxylic acids. Two hydrogen atoms that `N655` already had were only 0.57 Å from their oxygen atoms and were corrected |
| `N356`, `N448` | Oxygen atoms added |
| `E18` | Cubane bond lengths corrected |
| `N15` | Overlapping hydrogen atoms corrected |

<details>
<summary>All blocks with moved connection points (570)</summary>

E49, E50, E52, E53, E54, E56, E58, E59, E60, E61, E63, E64, E65, E66, E68, E70, E71,
E72, E73, E77, E78, E79, E80, E81, E83, E84, E85, E86, E87, E88, E90, E94, E95, E96,
E97, E98, E102, E104, E105, E108, E110, E111, E112, E113, E114, E115, E118, E119, E120,
E121, E123, E125, E126, E129, E130, E131, E132, E134, E137, E141, E142, E143, E145,
E146, E147, E148, E150, E151, E152, E153, E154, E156, E157, E160, E162, E163, E165,
E166, E169, E170, E172, E173, E174, E175, E176, E178, E181, E182, E183, E185, E186,
E188, E189, E191, E192, E193, E194, E196, E197, E201, E202, E205, E206, E208, E209,
E210, E212, E213, E215, E218, E219, E221, E222, E223, E224, E225, E226, E228, E229,
E230, E233, E234, N6, N8, N28, N29, N31, N34, N35, N36, N37, N38, N40, N44, N47, N48,
N49, N52, N53, N54, N55, N57, N58, N59, N62, N63, N65, N67, N68, N69, N70, N71, N77,
N78, N79, N80, N81, N82, N84, N86, N87, N89, N90, N91, N92, N93, N94, N95, N96, N98,
N99, N100, N101, N104, N105, N106, N107, N108, N109, N110, N111, N112, N116, N118, N119,
N120, N122, N123, N124, N125, N127, N128, N130, N131, N133, N134, N135, N136, N139,
N140, N142, N143, N144, N146, N147, N148, N149, N150, N151, N152, N153, N155, N156,
N160, N162, N166, N167, N168, N169, N170, N171, N172, N173, N174, N175, N176, N177,
N178, N182, N183, N184, N187, N188, N189, N191, N193, N194, N195, N196, N197, N198,
N200, N201, N202, N203, N205, N208, N209, N210, N211, N213, N214, N216, N217, N218,
N220, N222, N226, N227, N229, N231, N232, N235, N236, N237, N240, N241, N242, N243,
N244, N250, N251, N254, N255, N256, N257, N258, N259, N261, N262, N263, N264, N265,
N269, N270, N271, N274, N275, N277, N278, N279, N280, N283, N285, N286, N287, N288,
N289, N290, N292, N293, N296, N297, N298, N301, N302, N303, N304, N306, N307, N308,
N309, N310, N311, N312, N313, N314, N317, N318, N320, N323, N324, N325, N326, N327,
N328, N329, N330, N331, N332, N334, N336, N339, N340, N341, N342, N343, N344, N346,
N348, N350, N352, N355, N356, N357, N359, N360, N362, N363, N365, N367, N368, N369,
N370, N372, N374, N375, N376, N377, N379, N380, N382, N385, N387, N388, N389, N393,
N394, N395, N398, N399, N400, N401, N403, N404, N406, N407, N409, N410, N411, N413,
N415, N416, N417, N418, N419, N420, N421, N423, N424, N425, N426, N427, N430, N432,
N433, N434, N435, N437, N438, N439, N441, N442, N444, N445, N448, N450, N452, N454,
N456, N457, N460, N465, N468, N469, N471, N472, N473, N474, N475, N477, N478, N479,
N480, N482, N483, N484, N485, N486, N488, N489, N491, N492, N494, N498, N499, N500,
N501, N503, N504, N505, N506, N512, N513, N515, N518, N519, N522, N524, N525, N526,
N528, N529, N532, N533, N536, N538, N539, N542, N543, N545, N547, N548, N549, N551,
N552, N553, N554, N555, N556, N557, N558, N561, N562, N565, N567, N569, N573, N574,
N575, N578, N579, N581, N582, N585, N586, N588, N589, N590, N591, N592, N597, N598,
N601, N602, N603, N604, N606, N607, N608, N610, N611, N613, N614, N615, N617, N618,
N619, N621, N622, N624, N625, N627, N628, N629, N631, N632, N634, N635, N636, N637,
N638, N641, N642, N644, N645, N646, N647, N648, N649, N650, N651, N652, N653, N654,
N655, N657, N659, N662, N663, N664, N665, N666, N667, N668, N669, N673, N677, N678,
N679, N680, N681, N684, N687, N688, N691, N692, N694, N696, N699, N701, N702, N704,
N705, N706, N709, N712, N715, N717, N719.

</details>

<details>
<summary>All drawn blocks with new bond lengths (58)</summary>

E1, E2, E3, E4, E5, E6, E7, E8, E9, E10, E11, E12, E13, E14, E15, E16, E17, E19, E20,
E21, E22, E23, E24, E25, E26, E27, E28, E29, E30, E31, E32, E33, E34, E35, E36, E37,
E38, E39, E40, E41, E42, E43, E44, E45, E47, N1, N3, N4, N5, N7, N10, N12, N19, N20,
N23, N25, N535, N571.

</details>

<details>
<summary>All blocks with repeated bonds (81)</summary>

E6, E26, E42, E54, E77, E90, E91, E106, E125, E153, E170, E180, E198, E207, E232, N31,
N34, N39, N44, N49, N53, N78, N81, N83, N90, N94, N98, N104, N127, N135, N143, N147,
N149, N150, N157, N166, N178, N195, N200, N213, N260, N273, N311, N314, N330, N331,
N335, N344, N357, N360, N363, N366, N381, N389, N395, N407, N412, N416, N426, N432,
N454, N455, N535, N542, N556, N561, N562, N569, N576, N588, N602, N603, N630, N641,
N648, N655, N692, N694, N708, N713, N715.

</details>

Some other blocks are doubtful and were left unchanged, because their files do not show what is
correct. The [Handbook](./docs/handbook/data-sources.md#blocks-that-are-doubtful) lists them.

## [0.2.3] - 2026-05-30

### Fixed
- Relaxed the `pymatgen` dependency constraint by removing the `< 2024.0.0` upper
  bound (now `pymatgen >= 2023.8.10`). This resolves the unsatisfiable dependency
  set on Python 3.12, where `pymatgen >= 2024` is required. ([#36])

### Added
- NumPy-style docstrings across `src/pormake`.
- A comprehensive `pytest` test suite (unit, integration, and smoke tests) running
  on a CI matrix of Python 3.10–3.12 on Ubuntu and macOS.
- Tag-based PyPI publishing via GitHub Actions using OIDC Trusted Publishing:
  pushing a `v*` tag builds and publishes the release with no API token. ([#58], [#59])

### Changed
- Migrated project management from `poetry` to `uv`.
- Dropped support for Python 3.8 and 3.9; the minimum supported version is now
  Python 3.10.
- Routine dependency updates via Dependabot.

## [0.2.2] - 2024-06-27

_Released on PyPI. This release predates the changelog — see the
[commit history](https://github.com/Sangwon91/PORMAKE/commits/main) for details._

## [0.2.1] - 2024-01-13

### Added
- Building blocks with partial charge. Thanks to [@aniruddha-seal](https://github.com/aniruddha-seal)!

## [0.2.0] - 2023-09-24

### Added
- A module for extracting building blocks from MOFs (MOF Decomposer).

## [0.1.2] - 2023-09-07

_Released on PyPI._

## [0.1.1] - 2022-12-31

_Released on PyPI._

## [0.1.0] - 2022-12-31

- Initial public release on PyPI.

[Unreleased]: https://github.com/Sangwon91/PORMAKE/compare/v1.0.0...HEAD
[1.0.0]: https://pypi.org/project/pormake/1.0.0/
[0.2.3]: https://pypi.org/project/pormake/0.2.3/
[0.2.2]: https://pypi.org/project/pormake/0.2.2/
[0.2.1]: https://pypi.org/project/pormake/0.2.1/
[0.2.0]: https://pypi.org/project/pormake/0.2.0/
[0.1.2]: https://pypi.org/project/pormake/0.1.2/
[0.1.1]: https://pypi.org/project/pormake/0.1.1/
[0.1.0]: https://pypi.org/project/pormake/0.1.0/
[#27]: https://github.com/Sangwon91/PORMAKE/issues/27
[#28]: https://github.com/Sangwon91/PORMAKE/pull/28
[#29]: https://github.com/Sangwon91/PORMAKE/issues/29
[#36]: https://github.com/Sangwon91/PORMAKE/issues/36
[#57]: https://github.com/Sangwon91/PORMAKE/pull/57
[#58]: https://github.com/Sangwon91/PORMAKE/issues/58
[#59]: https://github.com/Sangwon91/PORMAKE/pull/59

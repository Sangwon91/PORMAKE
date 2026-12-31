# Architecture and invariants

> **At a glance**
>
> Readers turn files into descriptions, `Topology` turns a description into
> slots, and `Builder` puts blocks on the slots. Each stage knows only the stages
> before it. The invariants below hold this together, and each one names the test
> that fails when it is broken.

## From a name to a CIF file

```text
"tbo" ──> Database ──> bundled .cgd file ──> cgd.py ──────────┐
              │                                               ├─> NetDescription
              └──> rcsr.py: cache or download ─> rcsr_format ─┘        │
                                                                       v
                                                    connectivity.expand (checked)
                                                                       │
                                                                       v
   "N10" ──> Database ──> .xyz file ──> BuildingBlock              Topology
                                             │      (optional: * 2, lower_symmetry)
                                             │                         │
                                             └──────> Builder.build <──┘
                                                          │
             1. list fits     fits: all good rotations and permutations per node slot
             2. choose        orientation, choice: the most promising combinations
                              regular_nodes: of equally good ones the most regular
             3. assemble      Scaler: fit cell and nodes to the block sizes
                              shift the nodes to close the gaps between blocks
                              twist: lay linkers and turn them about their axes
                              layers: set the distance of layers and rods
                              fuse: drop X atoms, bond the atoms behind them
             2. and 3. again on the net of the structure with the least strain,
                              until nothing better comes out
                              equivalence: turn those linkers alike that the net
                              makes equivalent; methyl: make room for hydrogen
             4. settle        settling: move and turn all blocks together with the cell
                              until the bonds between them are least strained
                              if strain is left: other choices of step 2 settle, too
             5. methyl groups methyl_symmetry: turn them by the symmetry of all other atoms
             6. exchange      blocks that only take the place of others: caps, vacancies
                                                          │
                                                          v
                                                      Framework ──> platform/cif.py
```

`builder.py` only runs the stages. `cells.py` calls those that belong to one net: `mirroring.py` with
`arranging.py` for 1 to 3, then `alike.py`, and `settled_draft.py` for 4. If strain is left, it lets a
few other arrangements settle, and it repeats all this on a larger cell if that promises more. What passes from one stage to the next is a `Task`, which does not change, and a
`Draft`, a structure that is finished as far as it goes and knows its strain.

Rods and sheets take a separate path. `PeriodicBuilder.build` in
`src/pormake/rods_sheets/periodic_builder.py` replaces the stages of `Builder` with a
search over block orientations and joints, followed by a least-squares
refinement. It starts from the same `Topology` and ends in the same `Framework`.
`parallel_task.py` prepares the input, `arrangements.py` calls the stages of the search, and
`parallel_framework.py` makes the result.
The search runs on the smallest cell in which the net repeats with its blocks, which
`src/pormake/nets/repeats.py` finds: it has one layer for rods, and missing blocks count as
present. The result is then unfolded to the cell and the periods that were asked for, and
the blocks that take the place of missing ones are exchanged at the end, as in stage 6. A search
in the large cell would take longer and miss arrangements, because it does not know that rows of
rods have to close.

If the blocks do not suit each other there, `larger_cells.py` runs the same search on two cells of
the net, and then on four. It gives the search a task like any other, which shares what is known about
nodes and edges that look alike (`shared.py`). See [ADR 0015](../adr/0015-larger-cells-for-rods.md).

This is the path for parallel rods or sheets alone. If there are finite blocks on nodes as well,
or if rods lie on strands of a net in three directions, `mixed_nets.py` takes over:

```text
small_net     the smallest cell in which the net repeats with its blocks
along_rods, on_strands
              Topology and blocks to a puzzle: how often each block is there per period, how
              each may be turned, and which connection points may meet; the first for layers
              and chains, the second for nets in three directions
wiring        choose the partner of one connection point after the other, and keep the best
              partial choices
block_net     solve: with all bonds known, find cell, places and turns of least strain, with the
              period of each rod as a condition; refuse what does not close
arranger      run these for every puzzle, and sort what fits
mixed_arrangement
              missing blocks in their places, and the nodes of the net on the blocks
block_framework  bonds, slots and atoms of the Framework
```

Every rod contributes to the common period even before its first bond is
chosen. Use its first turn for that equation, since the lattice vector of
the block can point backwards. The search counts the entries it would
need for the next batch of joint equations and keeps completed drafts
when it reaches its [work limit](numerics.md).

If neither search finds a fit on a layer of rods, `rod_patterns.py` takes
two bonds of a finite block and finds pairs of rod sites with the same
angle between them. That fixes the turn of the block up to reflection.
Each of its remaining bonds must then point back along a rod bond. The
positions of the points determine which bonds reach the same rod image.
`rod_neighbors.py` chooses groups that cover every rod point once and
every slot at least once. It solves for the centers and cell vectors,
then checks that the other joints close to whole periods.

Two copies of the same finite block can differ slightly in a crystal.
When the directions do not match closely enough, a second pass uses
nearby directions to propose partners. Once the images are known,
least squares shares the errors around each cycle. The usual refinement
of rigid blocks and the same tests of the joints follow. A layer can
double along both axes if turning the rods through half a turn and
reversing their axes alternate independently. All these choices use
only the net and the blocks.

The X atoms of blocks made by `units.py` and `cut_blocks` carry the ends
of each cut through copying, renumbering and file exchange. The records
are part of the identity of a block when sharing objects, finding repeats
of the net and reusing orientations. For several bonds to one point,
match records by the atom and its neighbors first, then by element.

In a finite build, `partner_orders.py` groups fits by the atoms they put
next to each neighbor. Only groups close to the best fit compete on bonds.
The permitted hands of a node take part. If several nodes can turn
together without changing the score, the ordinary geometric choices take
precedence. Two images that want the same end of a linker can call for a
larger cell. Parallel rods and sheets compare the bonds of arrangements
with similar misfit, including those made by repeating a smaller cell.
Where every arrangement overlaps, the closest contact takes precedence.
In mixed nets, the geometric fit decides before the recorded partners.

Both builders use `bond_partners.py` to compare the bonds they made with
the original cuts. In a stack or a layer of rods the check follows the
placed ends into their actual periods, after removals and capping.
Where copies of a unit had different partners, both builders compare
sets of neighbors at individual atoms. They pool the counts for equivalent
atoms with the same possible sets, so numbering a symmetric linker from
the other end cannot cause a warning. The counts cannot establish which
neighbors occupy cis or trans positions at the same atom.

For finite blocks with several bonds per point, `arranging.py` can retry a
refused pairing by choosing bond counts for all neighbors together. It
tries to match each repeated atom to distinct partners, respecting given
orders. A linker can need its wider end at either node. If the fits
selected by partner leave unequal counts, geometry decides where the
wider ends go. The same holds if at each joint all pairings with matching
counts keep the same number of partners and surroundings. The builder
keeps a separate set of fits for each distribution of bonds.
If no pairing works, it rules out incompatible counts jointly
before comparing the orientations again. At either stage the first
assignment that still permits a minimum within tolerance breaks a tie.

Crystals are built again in two ways, for two purposes. `verify` tests whether the parts determine the
crystal, so it takes as little as possible from it: the bonds are known, `decomposer/any_directions.py`
begins at `block_net`, and in three dimensions `regular_start` finds a first cell from the bonds alone.
For a layer of rods, the search starts from the two lattice vectors and the centers of the blocks in
the crystal (`start="places"`). It finds the turns itself. The third vector gives the layer room
along its normal. No bond or period crosses that face, and only the first two vectors count in
the comparison. The check covers one layer and says nothing about the packing of layers.

`build` makes new materials and keeps everything in the crystal that the new blocks leave in place.

```text
whole_crystal   for every fragment the copy that is there, or a new block in its place
taking_places   turn a new block like the unit that was there, by its bonds, planes and atoms, and
                take its mirror image where the crystal has one; of equally good ways the same one
                for all copies of the unit
changed_net     start from all places in the crystal; if the cell changes, nets keep their fractional
                coordinates and layers their distance in angstrom
resting_blocks  the strain, which is zero between blocks that stay, as they are in the crystal;
                weak threads keep separate nets and layers where they are, because no joint does
new_block_starts  find the least strain from there; push the new blocks off a ridge, and turn new
                linkers about their axes if they cannot be joined or much strain is left
block_net       refuse what does not close
```

Stage 2 exists because the connection points of a node do not decide between
orientations that fit equally well. It has two estimates of what a choice does to the
net: one looks at the net as a whole, the other at every edge alone. Neither is always
right, so up to three choices of each are built, and the finished structures are compared.
If chiral blocks take part, the search is repeated without their mirror images. If strain or an
overlap is left after the blocks settled, it is repeated with both hands. No structure is built
twice.
The stages up to here choose each block by its neighbors. Where several choices are equally
good, equivalent places can get different ones, and the structure loses the symmetry that the
blocks would allow. `net_symmetry.py` finds the operations of the net and the groups of them,
from large to small, and keeps them for the nets that were used last. `regular_nodes.py` puts
the choice of node orientations first that the most operations keep, if it costs no more than
the best one. When the nodes are placed, `equivalence.py` does the same for the twist of the
linkers and the order of their ends: under a group, one linker decides how all its images lie.
The operations have to keep the blocks, and not the types of slots that the source of the net
gives: a file without a space group gives every node a type of its own.
The linkers become as alike as their shape allows, for
[a limited price](numerics.md#equivalent-linkers-and-nodes).

On a slightly distorted net, two shifts can each fit the nodes while their sum
does not. Before using shifts to group equivalent nodes, `nets/operations.py`
drops the least accurate shifts until every sum is present. It then checks the
rotations. Two rotations together can leave a fractional shift that must also
be present. The check uses fractions of a cell with the number of nodes as
denominator, since averaging a permutation cancels the node positions.
`nets/tests/test_operations.py` checks the products on the slots of distorted
supercells of `pcu`.

With `optimize_orientation=False`, the `Locator` finds one fit per node, and the net is
assembled once, without the shift of the nodes and the choice of the twist. A custom
locator has the same effect, because it has the last word on how blocks are oriented. See
[ADR 0003](../adr/0003-orientation-as-discrete-choice.md#decision).

Stage 4 exists because the other stages put every linker on the straight line between two
nodes, which is wrong for bent linkers, and because the scaler loses the symmetry of the net.
`settling.settle` gets the placed blocks, the pairs of connection points that meet, and the
cell. It knows nothing of nets and slots. `joint_net.py` numbers the blocks, names the lattice
vectors and turns the structure by the net that the joints form, so that it does not matter how
a source describes it. `joint_symmetry.py` finds the operations that these joints allow, and
`rigid_blocks.py` moves the blocks along the slope of the strain while a group of these
operations is kept. Where that leads to a ridge between two better arrangements, the symmetry
is lowered. The arrangement with the least strain is taken, or the more symmetric one of two
that are [as good](numerics.md#which-of-two-arrangements-is-taken). None is taken in which atoms
overlap more than before, or for which two nets would have to pass through each other
(`strands.py`). If nothing is gained, the structure stays as it is to the last digit. Afterwards the net gets the new
cell and node positions, layers are packed again, and everything in `info` is measured anew,
except for the fit of the nodes to the net. A custom scaler or locator, or
`optimize_orientation=False`, switches this stage off, for the same reason as above.
`settle=False` does so on request.

A stepped linker has two nearly parallel bonds. Fitting the ends alone can
give a poor twist when a symmetry operation exchanges them. If that turn and
the turn fitted to the whole block differ by at least the smallest
[`TURN_LIMITS`](numerics.md#settling) angle, `leaning_linkers.py` uses the
whole block fit when available. The same symmetry check still applies.

For the crossing check, a sphere encloses both ends of a strand before and after it moves.
`contacts.py` finds overlapping spheres in [batches](numerics.md#settling) of periodic images.
`strands.py` follows each pair in its given image over the whole path. Two passages in opposite
directions cancel only for that pair and image. A nonzero final count rules out the arrangement.
Otherwise the search continues until all batches have been checked.

Blocks that were cut from one crystal have halves of equal length at every bond, and fit
together without any gap or bend. So `settling.py` first closes the joints alone, from the
blocks and the scaled net. It keeps the result if

- every gap and bend is zero, and both halves of each bond have the same length,
- nothing but a common translation is free, as the derivatives of the joints tell,
- the atoms have room, and the nets are linked as before,
- and the full strain is less than that of the blocks as they were placed.

Such a fit also fixes a volume that the scaler had to choose, so `settled_draft.py` clears the
warning about the cell. In all other cases the ordinary search decides, for example for a ring
that can turn about two collinear bonds. Two separate arrangements can both fit exactly, and
derivatives see only one of them. The builder therefore closes the joints once more from the
result of the ordinary search, and takes the fit with less strain.

If the fit is not exact and no linker is bent or stepped, it is one more start of the ordinary
search: side groups can pass each other while only the joints count. Bent and stepped linkers
have such starts already. `src/pormake/assembly/tests/test_matching_halves.py` has a small
example of each case.

Stage 5 exists because methyl groups that turn one by one follow no symmetry. In stage 3 they
do so, to tell which arrangements have room. In the end, `atom_symmetry.py` finds the operations
that map all other atoms onto each other, whatever net and blocks they came from, and
`methyl_symmetry.py` turns the groups by as many of these as they can follow. A group on a mirror
plane has two ways to lie, and one on a twofold axis has none, so then subgroups are tried from
large to small. The first one is taken in which atoms overlap no more than if every group turned as
it likes. Of several with the same number of operations, the one counts that leaves the fewest atoms
different. The smallest cell is looked at first, since a longer one can lack operations that the
crystal has. Angles are measured from the atoms around, not from the hydrogen atoms as they are
drawn. These get the mean bond length and angle of the groups of their kind, and no other atom moves.
If atoms then overlap more than before and are closer, everything stays as it was.
The blocks in `info["before_settling"]` get the same hydrogen atoms.

Stage 6 is last so that a defect changes nothing else. If the caps of a missing linker took
part in stage 2, its neighbors could turn. Caps lie as the linker did, unless another
twist lowers the strain. Metal atoms can have another cap than the rest, and which end faces one
is certain only now. So stage 6 chooses the caps, with `suit_caps`, and `PeriodicBuilder` does the
same when all is in place. Protected by `src/pormake/assembly/tests/test_metal_caps.py` and
`src/pormake/rods_sheets/tests/test_periodic_metal_caps.py`. Open ends of blocks that replace no
other one, for example from a file, take part in all stages: atoms without a partner count as
strain.

Without stage 4, about two thirds of the time of a build go into stage 3, and nearly half of
this into the scaler. How long it takes depends most on the number of structures: 8 on
average and up to 25 in 240 random builds.

`pormake.decompose` goes the other way, from a CIF file to blocks and a net:

```text
CIF file ──> crystal.py    one arrangement of the atoms, bonds as (i, j, image)
                 │
             contents.py   framework, guests, ions, ligands, missing hydrogen
                 │
             cutting.py    which bonds separate units (a convention, no coordinates)
                 │
             units.py      equal parts become one block ──> recognition.py: its name
                 │
             network.py    vertices and edges ──> net_identity.py: the name of the net
                 │
             proof.py      build again with Builder or PeriodicBuilder, compare atoms
```

The net is named and the crystal is built again only when the user asks for it. The name is one with which
PORMAKE can build it. So sheets on top of each other are called `stack`, as `pormake.stack()` calls them, although RCSR
has chains too: its `qka` consists of chains that wind around each other, where no sheet can lie.

`framework_net.py` keeps identification of the graph separate from the
choice of blocks. `blocks_by_type.py` assigns types on the crystal's own
slots when a known net cannot take all units. `rods.py` projects mixed
frameworks onto a layer or chain. The proof still uses the full graph of
their bonds. The web page reads the same choice as a Python script.

Where atoms are disordered about a symmetry element, one arrangement is first chosen at every
place by itself. If that breaks the symmetry of the file, `common_symmetry.py` looks for the
largest subgroup of its operations under which every place keeps one of its best selections, and
arranges the copies of each place by it: ZIF-8 becomes I23 with one of the two positions of
each methyl group. A selection that costs more is never taken for the sake of symmetry. If no
subgroup suits all places, the one in the way is chosen as before. So is everything if the
search is given up, or if the numbers of atoms would change.

When a choice leaves a gap, `disorder.py` considers nearby positions too. Copies
can share a solution only if all the costs and conditions agree and no count
groups several positions around an atom outside the region. If the file is
ambiguous and the choice leaves only molecules, `connecting.py` tries paths
through the disordered positions between the atoms around them. It checks for
repetition with the bonds of the resulting crystal, including their cell images.
Such a choice is always a doubt. Only `ambiguous="accept"` takes it.

## Folders

Each folder in `src/pormake/` does one thing for the user and has its tests in `tests/`.
It may use only the folders in the third column. `tests/test_folders.py` lists these
with a reason and fails for any other. See
[ADR 0010](../adr/0010-folders-by-feature.md).

Folders meet only at what they declare. `__all__` in the `__init__.py` of a folder names the modules
that others may use, or for `database/`, `decomposer/` and `cli/` the classes and functions as well.
Every other module can be changed without looking at the rest of the package. The same test fails if a
folder uses a module that is not declared, and if one is declared that nobody uses. Before you add a
module to such a list, ask whether the function belongs in the folder that needs it.

The same holds for classes. If a class has its base class in another folder, it may replace public
methods and attributes only. Nobody who changes a private one looks at other folders, and what
replaced it would be ignored without a word.

No module may depend on itself through others, not even by an import inside of a function. The test
follows these as well.

Two limits keep the parts small. A module has at most 1,000 lines, without exception. Ruff refuses a
function whose complexity, which is about its number of branches, is above 12 (`C901`). The two older
functions that have more carry a `noqa`, and ruff reports each one that is no longer needed. Do not add
one: give the module or function that grows one task less.

Ruff also refuses `print` outside of the command line (`T20`), `global` (`PLW0603`), and code that
catches every error (`BLE`). Each exception says why in its `noqa`.
`tests/test_libraries.py` compares the libraries that the package imports with those that
`pyproject.toml` declares.

| Folder | What it does | May use |
| --- | --- | --- |
| `platform/` | What knows nothing of nets and blocks: messages, limits, CIF files | |
| `nets/` | Reads nets, finds their edges and slots, and lowers their symmetry | `platform` |
| `blocks/` | Molecules, rods, sheets and single atoms as building blocks | `platform` |
| `database/` | Gives nets and blocks by name, and names nets | All above |
| `assembly/` | Puts blocks on a net and lets them settle; caps and vacancies, also in finished frameworks | `platform`, `nets`, `blocks` |
| `rods_sheets/` | The same with rods and sheets | `platform`, `nets`, `blocks`, `assembly` |
| `packing/` | Stacks layers, puts copies of a framework into each other, and makes cells larger | All above except `rods_sheets` |
| `ranking/` | Tells which nets suit the shapes of blocks | `platform`, `nets`, `blocks`, `database`, `assembly`, `rods_sheets` |
| `decomposer/` | Takes a crystal apart into blocks and a net | All above except `packing` and `ranking` |
| `web/` | The local page | All above |
| `cli/` | The command `pormake` | `platform`, `nets`, `blocks`, `database`, `assembly`, `rods_sheets`, `ranking`, `web` |
| `compat/` | What only scripts for version 0.2 need | `platform`, `nets`, `blocks` |

Nothing else lies in `src/pormake/` but `__init__.py`, which offers the public names, and
`__main__.py`, which starts the command. If several folders need a module, it goes to the nearest
folder that all of them may use: `assembly/contacts.py` finds atoms that overlap,
`blocks/metals.py` says what a metal is, and `nets/neighbor_list.py` lists neighbors and bonds. It
goes to `platform/` only if it knows nothing of what PORMAKE is about. See
[ADR 0014](../adr/0014-nothing-loose-at-the-top.md).

Scripts for version 0.2 import from addresses such as `pormake.builder`, where there is no file any
more. `compat/old_addresses.py` has a table of them and leads each to the module at its new place, and
`compat/utils.py` holds the helpers of `pormake.utils`. Do not add other code there. If a module moves
that was in a release, enter its old address in the table. If one is removed, enter what to use instead.

Inside a folder, a module imports only from its own group and the groups above it.
`tests/test_handbook.py` reads the groups from this table and from the one below it, so a new module
needs a place here:

| Folder | Group | Modules | Responsibility |
| --- | --- | --- | --- |
| `platform/` | | `log.py`; `version.py`; `bounded.py`, `time_limit.py`; `cif.py`; `ase_values.py`; `input_checks.py`; `local_structure.py` | Messages; the version of the package; tasks with limits on time and memory; CIF files; cells and symbols of ASE with a type; refusing atoms, bonds and objects that no function can work with; the directions around a point, as slots and blocks have them |
| `nets/` | 1. Description | `net.py`, `periodic_graph.py`, `space_groups.py`, `neighbor_list.py` | What a net is; graphs that repeat; symmetry operations by symbol; neighbors of slots, and bonds of atoms |
| | 2. Readers | `cgd.py`, `rcsr_format.py`, `rcsr.py` | Text to `NetDescription`, without symmetry and slots; download and cache |
| | 3. Slots | `expanded_net.py`, `unit_cell.py`, `missing_edges.py`, `connectivity.py`; `net_slots.py`, `topology.py`; `operations.py`, `group_names.py`, `subgroups.py`, `repeats.py` | Description to a full cell with checked edges, also where the source leaves edges out; slots and types; groups of symmetry operations; their names; lower symmetry; the smallest cell and equal layers |
| `blocks/` | | `metals.py`, `metal_bonds.py`, `partners.py`, `block_file.py`, `block_symmetry.py`, `bond_checks.py`, `building_block.py`, `block_defects.py`, `periodic_block.py`, `periodic_index.py`, `single_atoms.py` | What a metal is, and how long its bonds are; files; point groups; bonds that are repeated, too long or missing; molecules, and which caps a block consists of; blocks that nothing can be built with; rods and sheets; finding and loading the bundled ones; nodes of one atom |
| `database/` | | `__init__.py`; `equilibrium.py`, `graph_walk.py`, `edge_matching.py`, `graph_isomorphism.py`, `graph_placement.py`, `net_identity.py`; `net_search.py` | Names to objects; which known net a graph is, with proof, and a `Topology` for any graph; which nets suit blocks with given numbers of connection points. No chemistry |
| `assembly/` | 1. One block, one choice | `contacts.py`, `choice.py`, `edge_ends.py`, `bond_partners.py`, `chirality.py`, `twist.py`, `several_bonds.py`, `joint_types.py`, `laying_linkers.py`, `fits.py`, `locator.py`, `cap_places.py`, `capping.py`, `draws.py` | Which atoms overlap; which costs count as equal, and the best choice for all nodes of a net; which end of a linker goes where; stereocenters; the angle between neighbors; linkers turned by it; good ways to place a node; where a cap has room; what to leave out |
| | 2. The net | `layers.py`, `scaler.py` | Cell and nodes for the sizes of the blocks |
| | 3. Joints and symmetry | `block_periods.py`, `moving_vectors.py`, `atom_pairs.py`, `relaxation.py`, `rigid_blocks.py`, `resting_blocks.py`; `group_elements.py`, `block_images.py`, `joint_net.py`, `joint_symmetry.py`, `net_symmetry.py`, `atom_symmetry.py` | The strain between blocks, its derivative and its minimum, also for blocks that are at rest where they are; products of operations, what they do to blocks, and which of them the joints or the net allow, or placed atoms have |
| | 4. All together | `regular_nodes.py`, `orientation.py`; `linker_states.py`, `linker_images.py`, `equivalence.py`; `methyl.py`, `methyl_choice.py`, `methyl_symmetry.py` | Which of the good ways, for nodes, linkers and methyl groups |
| | 5. Settling | `strands.py`, `candidates.py`, `leaning_linkers.py`, `settling.py` | Move all blocks with the cell: which nets stay linked, which arrangement is better, and to which sides bent linkers lean |
| | 6. Input | `typed_blocks.py`, `build_input.py`, `task.py`, `partner_orders.py`, `open_ends.py`, `located_nodes.py` | A block for every slot; what cannot be right; what stays the same during a build; ends without a neighbor; what the `Locator` alone would choose |
| | 7. Whole structures | `draft.py`, `assembling.py`, `alike.py`, `arranging.py`, `mirroring.py`, `settled_draft.py`, `cells.py`, `exchange.py` | A structure and its strain; put it together; make equivalent linkers and methyl groups alike in it; compare several; with or without mirror images; let it settle; on one or more cells of the net; caps and vacancies |
| | 8. The result | `owners.py`, `framework.py`, `donors.py`, `bond_lengths.py`, `doubts.py`, `report.py`, `builder.py` | The slot of every atom; the structure for the user; carbon atoms that do not bind metal atoms; bonds that are too short or too long; warnings about a finished structure, and which atoms overlap; `info`; run the stages |
| | 9. Finished frameworks | `edge_cells.py`, `whole_framework.py`, `defects.py`, `framework_draws.py` | Linkers in the same unit cell as their edges; which bonds end where a block is missing; take blocks out and put caps there; choose blocks at random by name |
| `rods_sheets/` | 1. Joints | `joint_lengths.py`, `sites.py`, `overlays.py`, `periodic_joints.py`, `pairings.py`, `block_net.py`, `changed_net.py`, `new_block_starts.py`, `joint_doubts.py` | How long a bond between two blocks is; the connection points of a block; linkers laid onto them, thousands at once; how rods and sheets meet a linker; which of their connection points can belong together; the arrangement of least strain for blocks whose bonds are known; the same for some new blocks in a crystal, and from which starts it is looked for; warnings about bonds |
| | 2. One block, one choice | `given_time.py`, `common_period.py`, `poses.py`, `wiring.py`, `block_framework.py` | Give up after a while; one period for all blocks; good ways to turn a rod; which connection points meet; a `Framework` from the result |
| | 3. All nets | `small_net.py`, `strand_choices.py`, `mixed_arrangement.py`, `arranger.py`, `along_rods.py`, `on_strands.py`, `rod_patterns.py`, `rod_neighbors.py`, `mixed_nets.py` | The cell in which a net is arranged and its strands; which strands rods can take; from joined blocks to a `Framework`; join the blocks of any net; finite blocks next to parallel rods and sheets; rods on strands; match all bonds of a finite block with rods; arrangements from these matches; choose between all of these |
| | 4. Parallel rods or sheets: search | `shared.py`, `parallel_task.py`, `layouts.py`, `copies.py`, `refinement.py`, `combining.py`, `small_cell.py` | What equal nodes and edges have in common; what stays the same during a build; blocks in a cell and how well they meet; which arrangements are one crystal; least squares; combine the orientations of all blocks; from the net to its smallest cell and back |
| | 5. Parallel rods or sheets: atoms | `placed_blocks.py`, `junctions.py`, `fusing.py`, `making_room.py`, `arrangements.py`, `larger_cells.py`, `parallel_framework.py` | Blocks in their slots; the fit of every bond; one crystal and its closest contact; turn linkers away from each other; all arrangements in order; the same on more cells of the net; the `Framework` |
| | 6. Entrance | `periodic_builder.py` | Choose the path by the net, and run it |
| `packing/` | 1. Pieces | `pieces.py`, `surroundings.py`, `copying.py` | What bonds and blocks hold together; the room between a piece and copies of it; a `Framework` of moved copies |
| | 2. Arrangements | `stacked_layers.py`, `interpenetration.py` | Which layer a structure has, and how it can be moved; where further nets have room |
| | 3. Entrance | `packing.py`, `supercells.py` | The functions for the user: layers and nets; larger cells |
| `ranking/` | | `nets.py` | Compare finite blocks with nets, rods with layers and sheets with a chain. Build the best and sort them |
| `web/` | 1. Basics | `assets.py`, `kept.py`, `messages.py`, `processes.py`, `identity.py` | The files of the page; answers that are kept; what a visitor is told when something goes wrong; tasks in processes of their own; which net something is |
| | 2. What there is | `nets.py`, `packings.py`, `blocks.py`, `defects.py`, `rankings.py`, `catalog.py`, `answers.py` | Nets, blocks and packings as the page shows them; caps and vacancies; the best nets; lists of all; how answers are sent |
| | 3. The choice | `selection.py`, `combinations.py` | What a visitor chose, as objects of the library; several blocks in one place |
| | 4. Building | `builds.py`, `batches.py`, `python_code.py`, `changes.py` | One structure or many; the same as a script; exchange, cap and remove afterwards |
| | 5. Crystals | `crystals.py`, `decompositions.py`, `exchanges.py` | Crystals of the visitor, their parts, and the blocks that suit the place of one |
| | 6. Requests | `request_body.py`, `crystal_requests.py` | From what a browser sends to objects |
| | 7. Entrance | `app.py`, `server.py` | Which address does what; the server |
| `compat/` | | `old_addresses.py`, `utils.py` | Where the modules of version 0.2 are now; its helpers |
| `cli/` | 1. Shared | `arguments.py`, `messages.py`, `build_report.py` | Values after an option; errors and warnings; what is printed about a structure |
| | 2. Commands | `build.py`, `topology.py`, `nets.py`, `web.py` | The options of each command, and what it does |
| | 3. Entrance | `program.py` | Find the command and run it |

Inside `src/pormake/decomposer/` the same rule holds, a module imports only from the
groups above it:

| Group | Modules in `src/pormake/decomposer/` | Responsibility |
| --- | --- | --- |
| 1. Base | `errors.py`, `options.py`, `elements.py`, `graph.py` | The error; the options and their values; what is a metal; graphs whose bonds carry an image |
| 2. Reading | `cif_file.py`, `selection.py`, `common_symmetry.py`, `positions.py`, `puzzle.py`, `equal_parts.py`, `bonding.py`, `connecting.py`, `disorder.py`, `valence.py`, `listed_bonds.py`, `crystal.py`, `hydrogen_bonds.py` | From a file to one arrangement of atoms with bonds and what the bonds of an atom tell about its charge and missing hydrogen |
| 3. Taking stock | `contents.py`, `hydrogen.py` | What every atom belongs to; charges; hydrogen atoms |
| 4. Units | `ligands.py`, `cutting.py`, `matching.py`, `units.py`, `periods.py`, `forms.py`, `recognition.py`, `network.py` | Cuts, blocks, their names, and how they are joined |
| 5. Building again | `comparison.py`, `crystal_scaler.py`, `rebuild.py`, `rods.py`, `any_directions.py`, `movement.py`, `framework_net.py`, `extension.py`, `blocks_by_type.py`, `laying_back.py`, `proof.py`, `taking_places.py`, `whole_crystal.py`, `exchanges.py`, `redesign.py` | Nets, frameworks made of the parts, and their distance from the crystal; which blocks suit the place of a unit |
| 6. Entrance | `decomposition.py`, `library_index.py`, `library.py` | One crystal; many files |

`src/pormake/__init__.py` loads the public classes on first use, so `import pormake` is
fast and starts nothing. The modules in `cli/` import the rest of the package only when a command
runs, so that `pormake --help` is fast as well. `subgroups.py` works on any object that has the attributes
of a `Topology`.

If a reader such as `head` stops early, the command returns 1 on a broken pipe without a
traceback. On Windows this can appear as `EINVAL` when writing to a pipe. The command
flushes even short output such as `--version` before Python shuts down.
Calling `cli.main(args)` with an argument list leaves the caller in charge of its streams.

`rcsr.py` is the only module that opens a network connection to another computer.
`web/server.py` listens for the browser of the user.

### How many linkers join two parallel blocks

In a layer of rods, one projected edge can stand for several linkers per period.
Turning a rod can exchange a single linker for a pair. If the linkers differ,
this changes the formula even when every connection point finds a partner.
For a crystal net of parallel blocks with a linker on every edge and more than
one linker family, the decomposition keeps the size of each bundle on its edge
slot. The optional `PORMAKE_LINKERS` comment in a CGD file gives these counts
in edge order. Repeated cells copy the counts with the slots. The periodic
builder distinguishes slots of different counts when finding a smaller cell
and checks the number of connection points on each side before ranking
arrangements. A net without those counts leaves that choice to geometry.
The separate test of reconstruction from bonds still infers the arrangement.

When a linker has several connection points at each end, the search
assigns them to the two ends in order. Each partial assignment must fit
distinct ports of at least one orientation on that side, including ports
in neighboring periods. Adding another point cannot repair a distance
that already failed. Trying the first end first keeps the order used to
break ties. The cache compares exact distances because rounding can put
two orientations on the same side of a tolerance when only one fits.

## Invariants

> **Key point**
>
> Users depend on the first five rows directly. Breaking one of them changes the
> results of existing scripts without an error message. Such a change needs the
> agreement of the maintainer and an entry at the top of the changelog that says
> what users have to do.

| Invariant | Why | Protected by |
| --- | --- | --- |
| **Slot numbers are public.** Nodes come first, by node type, then edges by class, each in the order in which the space group generates them. | Scripts write `bbs[33] = block`. A new order puts the block elsewhere and reports nothing. | `src/pormake/nets/tests/test_topology.py::test_slots_are_those_of_earlier_releases`, `src/pormake/nets/tests/test_topology_samples.py::test_slots_of_all_bundled_nets` |
| **Neighbors have a fixed order.** A node lists its edges by ascending slot number, an edge its two nodes in the order of the source. Every copy in a supercell keeps the order of the original slot. | `permutations` refer to positions in this list. | `src/pormake/nets/tests/test_topology.py::test_neighbors_are_listed_in_a_defined_order`, `src/pormake/nets/tests/test_topology.py::test_a_supercell_is_the_same_net` |
| **What scripts use stays until the next major version.** The names that `pormake` exports, the members of the objects behind them, their arguments with order and defaults, the keys of `info`, the options of the command and the names of the blocks. | A script that ran with 1.0 has to run with every 1.x. | `tests/test_interface.py`, which compares the package with a record |
| **A name means the net that RCSR publishes under it.** | Results are reported under this name in publications. | `src/pormake/nets/tests/test_topology_samples.py::test_all_bundled_nets_are_those_of_rcsr` |
| **The same input gives the same result.** Nothing is random; ties are broken by order, and linkers are drawn with a seed. Errors of the size by which computers differ change no choice. With NumPy 1.26, whose rounding is not the same every time, positions may differ by about 1e-7 ångström. | Results in publications must be repeatable. | `src/pormake/assembly/tests/test_build_orientation.py::TestInterface::test_builds_are_reproducible`, `src/pormake/rods_sheets/tests/test_build_periodic.py::test_two_builds_are_identical`, `src/pormake/assembly/tests/test_build_alike.py::test_rounding_does_not_decide_between_equal_arrangements`, `src/pormake/assembly/tests/test_build_noise.py`, `src/pormake/assembly/tests/test_joint_net.py::TestStandardFrame::test_equally_short_vectors_are_not_named_by_rounding`, `src/pormake/decomposer/tests/test_whole_crystal.py::test_rounding_errors_decide_nothing` |
| **Edges are computed from symmetry and checked.** The expanded net must reproduce every coordination number and, where the source has them, multiplicities, coordination sequences and the number of interpenetrating nets. Otherwise it is refused. If the source leaves room for two answers, the user is asked. See [what this does not show](#what-the-check-of-a-net-does-not-show). | A wrong edge gives a structure that looks fine and is another material. | `src/pormake/nets/tests/test_connectivity.py::test_a_wrong_sequence_is_never_accepted`, `src/pormake/nets/tests/test_connectivity.py::test_contradictory_records_are_refused`, `src/pormake/nets/tests/test_connectivity.py::test_nets_that_sequences_cannot_tell_apart`, `src/pormake/nets/tests/test_connectivity.py::test_a_choice_between_numbers_of_copies_is_not_made_silently` |
| **The operations of a net are a group**, also if its cell is only almost as symmetric as another one. | Blocks are made alike by products of operations, and one that is missing stopped the build. | `src/pormake/nets/tests/test_operations.py` |
| **An edge is two nodes and a lattice image**, never a position or a distance. Each end must name an existing node. A node lists an edge to its own image twice, once in each direction. | Two edges can share a midpoint, and two nodes can be joined several times. Each end needs its own connection. | `src/pormake/nets/tests/test_topology.py::test_supercell_keeps_edges_that_cross_at_their_midpoints`, `src/pormake/nets/tests/test_topology.py::test_both_images_of_an_edge_need_a_connection`, `src/pormake/assembly/tests/test_edge_ends.py` |
| **Lattice arithmetic and the numbers of pairs and places must work with 32-bit default integers.** | Overflow in a browser can merge two different pairs or keep a search from ending. | [`make test-browser`](verification.md#integers-in-a-browser), `tests/test_small_integers.py` |
| **Bonds come from the slots, never from the orientation of the blocks.** Turning blocks changes neither the atoms nor the number of bonds of any atom, and makes the fit at most a little worse, by the limits in [numerics.md](numerics.md#placing-nodes-and-scaling). | Orientation is an improvement of the geometry. It must not change the material. | `src/pormake/assembly/tests/test_build_orientation.py::test_everything_but_the_twist_stays_as_good` |
| **Settling moves whole blocks and nothing else.** Every block keeps its shape and its hand, permutations and bonds stay the same, and nets that interpenetrate stay linked as they were. No structure gets more overlap, and none gets more strain than the accuracy of its blocks explains. | A better geometry must not be another material, and blocks are known better than anything that could be changed in them. | `src/pormake/assembly/tests/test_settling.py::TestResult`, `src/pormake/assembly/tests/test_settling.py::TestUnusualNets`, `src/pormake/assembly/tests/test_strands.py`, `src/pormake/assembly/tests/test_build_settled.py::TestChoices`, `src/pormake/assembly/tests/test_build_settled.py::TestSafety`, `src/pormake/assembly/tests/test_build_settled.py::TestCells::test_nothing_changes_where_nothing_is_gained` |
| **A defect moves nothing else.** Blocks in slots that are neither removed nor next to a removed node have the same atoms, positions and bonds as in the whole structure. This holds whether they are left out before a build or taken out of the finished framework. | Differences between the two structures are then due to the defect. | `src/pormake/assembly/tests/test_build_defects.py`, `src/pormake/rods_sheets/tests/test_periodic_defects.py`, `src/pormake/assembly/tests/test_defects.py` |
| **A layer of a net is one period of its rods, a chain one of its sheets.** A longer or wider cell gives the same crystal as the smallest one. | Slots then name single linkers, so the same functions take blocks out of all frameworks. | `src/pormake/rods_sheets/tests/test_periodic_defects.py::test_layers_of_the_net_are_periods_of_the_blocks`, `src/pormake/rods_sheets/tests/test_periodic_defects.py::test_a_repeated_net_gives_the_same_crystal` |
| **A linker lies on its own edge, not on the same edge of another cell.** The bonds between the placed blocks lead to the nodes that the net gives, up to whole periods of rods and sheets. | The crystal is the same either way. In a larger cell, though, a node would be taken out together with the linkers of another one. | `src/pormake/packing/tests/test_supercells.py::test_linkers_are_next_to_the_nodes_of_the_net`, `src/pormake/assembly/tests/test_edge_cells.py` |
| **A larger cell is the same structure.** `make_supercell` numbers the slots as `topology * repeats` does, and a build on that net has the same atoms in the same places. With rods or sheets, it can list them in another order and have cell vectors that differ by whole periods of these blocks. If a block is missing in each cell, the pattern of the missing blocks is then another one. | Numbers of slots then mean the same in both, and the same seed draws the same blocks. | `src/pormake/packing/tests/test_supercells.py`, `src/pormake/rods_sheets/tests/test_periodic_defects.py::test_a_larger_cell_can_be_made_before_or_after`, `src/pormake/assembly/tests/test_draws.py::test_a_framework_loses_the_same_blocks_as_its_net` |
| **Rods and sheets are joined by exactly the bonds that their net has.** Every connection point has one partner, and the bonds are fixed before anything is moved. If a joint stays open by more than 0.5 ångström or bent by more than 30 degrees, or if a period is stretched by more than 2 %, the build is refused, and the error names the place and the size. | A wrong bond gives a structure that looks fine and is another material. | `src/pormake/rods_sheets/tests/test_block_net.py::test_every_connection_point_needs_one_partner`, `src/pormake/rods_sheets/tests/test_block_net.py::test_joints_that_do_not_close_are_refused`, `src/pormake/rods_sheets/tests/test_block_net.py::test_periods_that_do_not_agree_are_refused`, `src/pormake/rods_sheets/tests/test_mixed_nets.py::test_the_worst_joint_is_named` |
| **A bond to a rod or sheet is as long as its two elements ask for.** In rods and sheets, a connection point is in the middle of a bond that was cut, and in finite blocks it is at the radius of its atom. `joint_lengths.py` alone knows which of the two counts. The files keep the bonds as they were cut, and `Builder`, which has finite blocks only, adds up two radii. | Half of a Zn–N bond and the radius of nitrogen add up to 1.75 ångström instead of 2.08, and the cell is too small. | `src/pormake/rods_sheets/tests/test_joint_lengths.py::test_the_length_follows_from_what_is_joined`, `src/pormake/rods_sheets/tests/test_joint_lengths.py::test_pillars_are_as_far_from_zinc_as_in_the_crystal` |
| **A proof says what it took from the crystal.** In three dimensions `verify` tries the bonds of rods and sheets first. For a layer of rods it always starts from the places in the crystal. The conclusion reports this even if another framework fits less well. | Such a start tests whether the blocks fit together there. Finding the crystal from the bonds alone is a separate question. | `src/pormake/decomposer/tests/test_any_directions.py::test_the_proof_says_that_it_started_from_the_crystal`, `src/pormake/decomposer/tests/test_whole_crystal.py::test_a_layer_of_rods_is_verified`, `src/pormake/decomposer/tests/test_decomposition.py::test_the_closer_framework_can_need_the_places_in_the_crystal` |
| **Without new blocks, a rebuilt crystal is the crystal.** `build` has all of its nets and layers, atom for atom and bond for bond. New blocks move the others only by pushing or pulling them. | The packing, the turn of every ring and the distance of layers follow from no part. Whoever exchanges a linker wants the rest as it was measured. | `src/pormake/decomposer/tests/test_whole_crystal.py`, `src/pormake/decomposer/tests/test_unit_bonds.py`, `src/pormake/assembly/tests/test_resting_blocks.py`, `src/pormake/rods_sheets/tests/test_changed_net.py` |
| **Chance draws linkers, not types.** Each linker has one lot, which depends only on the seed and its slot, and counts for one type only: its class, if that is drawn from, else its type of edges. A share is rounded for all types that have it together. | The number that is reported is the number that is missing, whatever the symmetry and the order of the choices, and the draws of two types are independent. | `src/pormake/web/tests/test_web_defects.py::test_no_linker_is_drawn_twice`, `src/pormake/web/tests/test_web_defects.py::test_classes_are_drawn_independently`, `src/pormake/web/tests/test_web_defects.py::test_shares_stay_when_the_symmetry_is_lowered` |
| **Every draw of nodes can be taken out.** A rod or sheet has one lot for all of its periods, and nodes that `remove_nodes` would refuse are passed over. | A draw by chance must not end in an error. | `src/pormake/rods_sheets/tests/test_periodic_defects.py::test_rods_that_can_be_missing_together_are_drawn`, `src/pormake/assembly/tests/test_draws.py::test_the_last_node_is_never_drawn` |
| **Cut bonds stay with their connection points.** The builder uses the partners on either block, keeps explicit orders and reports changes of element and of the number of bonds. | Reversing a linker or exchanging arms can change the bonds even when the fit is perfect. | `src/pormake/assembly/tests/test_partners.py`, `src/pormake/assembly/tests/test_partner_geometry.py`, `src/pormake/rods_sheets/tests/test_partners_periodic.py`, `src/pormake/web/tests/test_web_decompositions.py` |
| **A cut bond keeps its type.** A new joint takes the type shared by the two ends, or a single bond if they disagree. A rebuild in the crystal uses the labels of each copy, including the individual bonds at a shared point. | Replacing every aromatic bond by a single bond changes a ring even when all atoms stay in place. | `src/pormake/decomposer/tests/test_roundtrip.py`, `src/pormake/assembly/tests/test_crystal_joints.py::test_only_matching_ends_give_a_multiple_bond`, `src/pormake/rods_sheets/tests/test_build_periodic.py::test_two_points_of_one_linker_atom_keep_their_types` |
| **One joint joins two copies of units.** With finite blocks a point holds every bond to one neighbor. A shift by a period of either rod preserves their joint. | The number of neighbors gives the slot. Counting bonds would turn a chelating linker into a node. | `src/pormake/decomposer/tests/test_blocks_by_type.py::test_one_point_per_neighbor`, `src/pormake/decomposer/tests/test_unit_bonds.py::test_crossings_related_by_whole_periods_share_a_joint`, `src/pormake/assembly/tests/test_several_bonds.py`, `src/pormake/blocks/tests/test_joint_bonds.py`, `src/pormake/assembly/tests/test_crystal_joints.py` |
| **Each connection point on a rod is used once**, even if several point towards one neighbor. | A turn of the next rod may need a second cell. | `src/pormake/rods_sheets/tests/test_rod_neighbors.py` |
| **A saved type keeps its slots.** The order of nodes and edges within each list stays fixed. | Exchanging a linker must affect the same edges after reading the file. | `src/pormake/nets/tests/test_topology.py::test_write_cgd`, `src/pormake/decomposer/tests/test_blocks_by_type.py::test_a_linker_and_a_direct_bond_on_one_pair` |
| **An open end has no bond.** `BuildingBlock.anchors` holds -1 there, which must be tested for before it is used as an index. | -1 would mean the last atom, and a wrong bond would follow without an error. | `src/pormake/assembly/tests/test_build_open_ends.py`, `src/pormake/blocks/tests/test_building_block.py` |
| **A bond carries the lattice image it leads to**, from the slot to the CIF file. Folding atoms into the cell moves them by whole lattice vectors only. | The nearest copy of an atom is the wrong one when a bond is stretched, and a shifted atom changes bond lengths. | `src/pormake/assembly/tests/test_build_orientation.py::TestJoints::test_bonds_lead_to_the_copies_that_the_net_joins`, `src/pormake/assembly/tests/test_framework.py::test_wrap_changes_no_distance` |
| **Input that cannot be right is an error; a poor fit is a warning.** A block needs one connection point per neighbor of its slot. Blocks that fit badly are built, and the log and `info` say how badly. | Users screen many combinations and sort them by the numbers in `info`. | `src/pormake/assembly/tests/test_builder.py::test_node_block_must_have_one_connection_point_per_neighbor`, `src/pormake/assembly/tests/test_build_orientation.py::TestJoints::test_long_joints_are_reported` |
| **A collapsed cell is unusable.** `Builder` skips the contact search and sets `min_contact` to zero. The log and `find_doubts` warn that atoms may overlap and report unusual bond lengths already measured between blocks. | A collapsed cell can have too many neighboring images to search safely. The zero tells us nothing about the distance to the closest atom. | `src/pormake/assembly/tests/test_build_orientation.py::TestCollapsedCell::test_build_finishes_and_names_the_block`, `tests/test_stable_crystals.py::test_collapsed_cell_warns_of_possible_overlap`, `tests/test_stable_crystals.py::test_collapsed_cell_reports_the_short_joint` |
| **A decomposition accounts for every atom.** Each atom of the unit cell is in exactly one entry of `Decomposition.contents`, and what was left out of the file is in `set_aside` with the reason. | An atom that disappears silently makes a wrong answer look right. | `src/pormake/decomposer/tests/test_contents.py::test_every_atom_belongs_to_one_entry` |
| **A decomposition does not depend on how the crystal is written down**: cell, origin, order of the atoms. | They are choices of the author of the file, not properties of the crystal. | `src/pormake/decomposer/tests/test_roundtrip.py::test_random_frameworks_come_back`, `src/pormake/decomposer/tests/test_unit_bonds.py::test_a_name_stays_with_its_bonds_when_atoms_are_reordered` |
| **Symmetry decides only between arrangements that agree equally well with the file.** The number of atoms of each element is the same as without it. | More symmetry must not cost agreement with the measurement. | `src/pormake/decomposer/tests/test_common_symmetry.py` |
| **Cutting sees elements and bonds, never coordinates or names of materials.** | A rule for one material breaks another one. | Review |
| **Permutations given by the user are never changed.** | They are the way to repeat or to control a build. | `src/pormake/assembly/tests/test_build_orientation.py::TestInterface::test_given_permutations_are_respected`, `src/pormake/assembly/tests/test_build_orientation.py::TestGivenPermutations::test_those_of_a_framework_reproduce_it` |
| **Inputs stay unchanged.** Scaling, lowering the symmetry and building return new objects. | Users build many frameworks from one `Topology` and one block. | `src/pormake/assembly/tests/test_scaler.py::test_scaling_keeps_connections_and_leaves_the_input_alone`, `src/pormake/nets/tests/test_subgroups.py::test_lowering_leaves_the_original_alone` |
| **Importing the package writes no file.** Loading a net does not write into the package either. | Packages are often installed in read-only places and used by several processes at once. | `src/pormake/platform/tests/test_log.py::test_import_creates_no_file`, `src/pormake/database/tests/test_database.py::test_loading_writes_nothing_into_topo_dir` |
| **Only `rcsr.py` uses the network**, only when a net is neither bundled nor cached or when nets are searched for the first time, and never when `PORMAKE_OFFLINE` is set or the files of RCSR are given. The request names only the library and its version. | Clusters have no network, and a library must not report on its users. | `src/pormake/nets/tests/test_rcsr.py::test_offline_client_never_opens_a_connection`, `src/pormake/nets/tests/test_rcsr.py::test_request_identifies_only_the_library_and_its_version`, `src/pormake/database/tests/test_database.py::test_download_disabled_never_consults_rcsr`, `src/pormake/database/tests/test_database.py::TestGivenRcsrFiles` |
| **The command and the web page hold no chemistry.** Everything they build, the Python API builds from the code they show. | Otherwise two versions of the science drift apart. | `src/pormake/web/tests/test_web_build.py::test_python_code_builds_what_the_page_builds`, `src/pormake/web/tests/test_web_code.py::test_code_gives_the_file_of_the_page`, `src/pormake/web/tests/test_web_decompositions.py::test_the_code_does_what_the_page_does` |
| **One module writes CIF files, and it writes all or nothing.** A failure raises and leaves an existing file alone. | A half-written file looks like a result. | `src/pormake/platform/tests/test_cif.py::test_inconsistent_input_raises_and_keeps_the_existing_file`, `src/pormake/assembly/tests/test_framework.py::test_a_failed_write_raises_and_keeps_the_existing_file` |
| **Calculations touch nothing but their arguments.** The modules that read files, look at the clock or start processes are listed with their reasons. Random numbers always have a seed. | A result can be repeated only if nothing else has an influence on it. | `tests/test_outside_world.py` |
| **The addresses of version 0.2.3 work.** An old address gives the same module object as the new one. | Scripts for 0.2 are attached to publications. Some replace something in a module, or load pickled objects. | `src/pormake/compat/tests/test_old_addresses.py` |
| **A download replaces the cached file only when it is complete.** | Several processes share the cache, and a cut-off file can hold thousands of good records. | `src/pormake/nets/tests/test_rcsr.py::test_failed_update_keeps_the_cached_file`, `src/pormake/nets/tests/test_rcsr.py::test_download_cut_off_after_many_good_records_is_rejected` |

### What the check of a net does not show

Published numbers describe which nodes are joined, not where they are. Two things
stay unproved when a source leaves out the ends of its edges:

- **Entanglement.** How woven strands or interpenetrating nets pass each other.
- **The embedding.** Some nets can be drawn in several ways with the same symmetry,
  the same nodes and the same sequences.

In both cases PORMAKE takes the shorter edges. Rods are checked least, because RCSR
publishes no sequences for them: only coordination numbers and, where the name tells
it, the number of strands.

## The 3D view

`src/pormake/web/static/viewer.js` is all that the page knows of the view, but for the colors of the
elements and the arithmetic, which `sketch.js` takes for its flat drawings. The files in
`render/` behind it know neither the page nor the server. `src/pormake/web/tests/test_page_modules.py`
checks both, and that no script depends on itself.

| Question | Files |
| --- | --- |
| What is drawn? | `cif.js`, `pieces.js` (which building blocks of an endless structure), `faces.js` (which of them are on a face of the cell), `hydrogen.js` (hydrogen bonds, which no file lists), `scene.js` (spheres, cylinders and their materials), `polyhedra.js`, `elements.js` |
| When is a frame drawn? | `frames.js` starts and stops the frames, chooses how many pixels to draw and blends in the traced picture |
| How does it look in motion? | `raster.js` with `glsl-raster.js`: visible surfaces, shadows, occlusion, light, smooth edges, depth of field |
| How does it look at rest? | `path.js` with `glsl-path.js`: path tracing and its denoiser; `bvh.js` finds what a ray meets |
| What do both share? | `glsl-common.js` (shapes, materials, camera), `studio.js` (lamps, table, backdrop), `albedo.js`, `finish.js` with `glsl-finish.js` (glare and film), `gl.js` (programs and textures), `math.js` |
| Where does the user look? | `camera.js`, and `flight.js` for the way through the pores |
| What can the user find out? | `pores.js`, `ruler.js` |
| What can the user choose and keep? | `tools.js`, `picture.js`, `film.js` (MP4), `model.js` (GLB) |
| What do other pages use? | `own.js` (scenes whose parts move), `parts.js` (molecules and structures as parts), `painter.js` (pictures without a view), `check.js` (says what is wrong with an argument) |
| What runs beside the page? | `background.js`, `worker.js` |

Six rules hold it together:

- **Nothing is drawn when nothing changes.** `Frames.go` starts the frames, and they end
  when the picture is finished.
- **The computer stays usable.** The view measures how long its work takes and does less at
  once if needed: fewer pixels in motion, smaller steps at rest. Long calculations on the
  processor run in `worker.js`.
- **Motion is as sharp as there is time for.** All pixels are tried again when frames are
  smooth, and one late frame changes nothing. There are fewer pixels than an ordinary screen
  has only if frames take more than 60 ms. The time between frames decides, not the clock of
  the graphics processor, which told 60 ms of frames that came every 17 ms.
- **Both pictures have the same light.** A material or lamp that changes in one of them
  changes in the other, or the picture jumps when it comes to rest.
- **The model turns, the studio does not.** The camera, the lamps and the table stay where
  they are, as on a turntable, so the light falls well on every side.
- **A tree of the scene is never older than the scene.** Path tracing and reflections find
  what a ray meets with a tree that takes a while to make. When parts move, it is dropped at
  once, and a new one is made when they are at rest. Until then there is no ray that could
  meet what is no longer there.

### The 3D view for other pages

Other pages can use the view without the rest of the web app. They serve the folder
`pormake/web/static`, of which they need `viewer.js`, `viewer.css` and `render/`, and
import from `viewer.js` as a module. Nothing is loaded from elsewhere.

```html
<link rel="stylesheet" href="/static/viewer.css">
<div id="view" style="position: relative; width: 600px; height: 400px"></div>
<script type="module">
  import { Viewer, crystalParts } from "/static/viewer.js";

  const { cif, owners } = await (await fetch("/HKUST-1.json")).json();
  const viewer = new Viewer(document.getElementById("view"));
  const { parts } = crystalParts(cif, { owners });
  viewer.showParts(parts);
  viewer.onPick = (source) => console.log(source);
  let time = 0;
  viewer.onFrame = (seconds) => {
    time += seconds;
    if (time < 5) viewer.move([{ part: 0, shift: [0, 0, time] }]);
  };
</script>
```

Here `cif` is what `Framework.write_cif` writes, and `owners` is
`framework.atom_slots.tolist()`. They have the same order of atoms.

The element needs a size and `position: relative`. The colors around the picture come from
the CSS variables `--page`, `--text`, `--muted`, `--accent`, `--bad` and `--selected`.

| Name | Use |
| --- | --- |
| `Viewer` | A view in an element. `showParts` shows a scene of one's own, `move` moves its parts, `showNet`, `showBlock` and `showStructure` show what the web app shows. `look` moves the camera, `allow` says what hands can do, and `shareTable` gives two views one table. `onPick`, `onFrame`, `onDraw`, `onRest` and `onZoom` tell the page what happens. `destroy` gives everything back |
| `Painter` | Pictures of scenes on canvases of the page. One painter needs one WebGL context for any number of pictures; browsers allow about 16 |
| `moleculePart`, `crystalParts`, `cellPart` | A molecule, the blocks of a structure and the edges of a cell as parts |
| `elementLook`, `typeColor` | The look of an element, and the color of a type of node or edge |
| `STUDIOS` | The lamps, table and backdrop of `bright` and `dark`, to make others from |
| `turnAbout`, `combineTurns` | Turns as quaternions `[x, y, z, w]` |

Lengths are in ångström. All data are plain objects and lists, described by the types `Part`
and `Look` and the comments in `viewer.js`. A wrong argument is an error that says what is
wrong and where, and then nothing has changed.

- **Public** are the names that `viewer.js` exports, the methods and fields of `Viewer` and
  `Painter` with a comment that begins with `/**`, and what these comments say. A change
  that breaks a page needs an entry in the changelog.
- **Everything else may change at any time**: the files in `render/`, all other fields, and
  how the picture looks to the last pixel.

`src/pormake/web/tests/view_checks.js` uses the view as such a page does. It fails when a public
name is missing or new, or does not do what is written here. Add a check for each new name.

A page can place the model beside its text and still let a hand turn it. `offset` says where
the target appears, from the middle to the right and up, in halves of the height of the picture.
It stays there when the model turns. What `look` does not name goes on, so a page can call it in
every frame, and the model still swings when the hand lets go:

```js
viewer.allow({ pan: false, roll: false, center: false, wheel: ({ clientX }) => clientX > 600 });
viewer.onZoom = (factor) => { size = Math.min(4, Math.max(1, size * factor)); };
viewer.onFrame = () => viewer.look({ target: [0, 0, 0], offset: [0.6, 0], distance: 80 / size });
```

Everything that `allow` forbids is left to the browser. The page scrolls with the wheel, and two
fingers enlarge it. To let one finger scroll upright and turn the model otherwise, set `touch-action:
pan-y` for `.view-canvas`.

Two views on top of each other, of which one shows only a part of the model, have two tables,
and so two shadows. `part.shareTable(whole)` puts the table of the first where the second has it.

When one crystal in a row fills the picture, `light` can give it the full detail of the
shadows. Give the sphere in the same coordinates as the target of `look`, with a positive
radius in ångström. Both calls can go in `onFrame`. Repeating the same values draws nothing.

```js
const center = [36, 0, 0];
viewer.look({ target: center, distance: 80 });
viewer.light({ center, radius: 24 });
```

Leave room for the shadow on the table. Shadows fade over the outer fifth of the radius
and disappear at its edge, both in motion and when rays take over. The lamps move their
maps by whole pixels so that a shadow stays on the same atoms as the center moves.
The camera still takes the whole scene into account for clipping, zoom and `fit`. Picking
works everywhere. Each view chooses its own sphere, even with a shared table. Moving
parts keeps it. `viewer.light(null)` or showing a new scene lights the whole scene again.

`move` is made for thousands of changes in every frame. Parts that turn and shift as a whole take
half as long as their spheres and cylinders one by one.

A page that copies the picture, for example to a canvas of its own, does so in `onDraw`.
Browsers may empty the canvas of the view after that, and not every frame draws a new picture:

```js
viewer.onDraw = () => context.drawImage(viewer.canvas, 0, 0);
```

Ask for `viewer.canvas` each time. Browsers give about 16 views a graphics processor and take it
from the oldest one for a further view, and WebKit counts views that were destroyed, too. A
view that lost it asks again after 2 seconds, then after 4 and so on, or at once when it is
clicked, and that takes a new canvas. `viewer.message()` says when it is lost, and when the
browser cannot trace rays; the controls below the view show it.

Every bond that `moleculePart` and `crystalParts` draw names its atoms, as there are not as
many cylinders as bonds: atoms that overlap have none between them.

```js
for (const { cylinders } of parts) {
  for (const { source, between } of cylinders) {
    if (source?.kind === "bond") console.log(source.atoms, between);
  }
}
```

A pointer finds what is up to 12 pixels away, and first what is closest: right under it, up to
5 pixels away, and then the rest.

Two choices suit pages with many or small pictures. The quality `sharp` draws all pixels
while something moves and traces no rays, and `drawNow` draws all frames that a picture
needs at once, instead of one with each frame of the screen.

## What a framework tells about its making

`Framework.info` keeps the steps of a build for programs that show or check them. All are in
one frame: the axes and the origin stay, and no block jumps to another cell between two steps.

| Step | Net | Blocks |
| --- | --- | --- |
| Blocks placed on the scaled net | `info["before_settling"]["topology"]` | `info["before_settling"]["located_bbs"]` |
| After settling | `info["topology"]` | `info["located_bbs"]` |
| Finished | the same | `framework.atoms`; `framework.atom_slots` holds the slot of each |

The connection points `X` of the blocks are no atoms of the framework. With `wrap=True`,
atoms lie in the cell and are whole lattice vectors away from those of the blocks. A block
that replaces another one, such as a cap, comes in after settling, so the first step still
has the other one. `PeriodicBuilder` places and refines blocks in one step and has no
`before_settling`, and packed frameworks have none either.

`atom_slots` compares the atoms with the blocks, so it still works when atoms were relaxed,
listed in another order or packed. If atoms were added or removed, it is an error, because
a wrong slot would look like a right one. Protected by
`src/pormake/assembly/tests/test_build_steps.py`.

## Trust boundaries

Four inputs come from outside:

- **Files from RCSR.** `rcsr.py` limits their size and checks that they are
  complete. The second address has no HTTPS, so a file from there could have been
  changed on the way; a warning says so. `rcsr_format.py` skips a damaged record with a warning and never
  executes anything from it.
- **Crystals.** CIF files are read as text and never executed. Every search in the
  decomposer has a limit, and `Library.add` handles each file in a process of its own
  with limits on time and memory, so that one file cannot stop the others. The web page
  does the same. There the name of a file is only shown and never used as a path
  (`src/pormake/web/tests/test_web.py::test_malformed_wishes_about_a_crystal_are_refused`).
- **Names.** `Database.get_topology` refuses names that contain a path, because a
  name becomes part of a file name.
- **Requests to the web page.** There is no login. Every request passes the host
  and origin checks in `src/pormake/web/app.py` first, so that another web site
  cannot use the browser of the user to reach the page. Requests to `/api/` also need
  the header `X-Pormake: 1`, which a page of another site cannot send
  (`src/pormake/web/tests/test_web.py::test_requests_without_the_mark_of_the_page_are_refused`).
  `src/pormake/web/request_body.py` reads what a request says and refuses what the page
  would not send. A connection answers several requests, but only after requests without a
  body: what nobody read of a body would be taken for the next request, without the checks of
  the browser that sent it
  (`src/pormake/web/tests/test_web_server.py::test_connections_stay_open_where_that_is_safe`).
  Uploaded blocks are limited in size, and their temporary file is removed
  as soon as it is read. Each build runs in a process of its own. It is stopped when it needs too
  much memory or time, and when the visitor leaves. The structures of a batch are kept
  in files, which are removed when the page ends, also by `SIGTERM`, `SIGHUP` or Ctrl+Break
  (`src/pormake/web/tests/test_web_server.py::test_nothing_is_left_on_the_disk`). Messages
  to the page name no directories.

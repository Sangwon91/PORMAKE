# Domain model

> **At a glance**
>
> A net has slots. A building block goes on each slot. Connection points of
> neighboring blocks meet, and the atoms behind them are bonded.

## Net

A **net** is a periodic graph: points (nodes) joined by lines (edges) that repeat
in space. It says what is connected to what. Its size has no meaning, because
the scaler replaces it. RCSR names nets with short symbols such as `pcu`, `tbo`
or `dia`.

Two classes hold a net, at two stages:

| Class | File | Holds |
| --- | --- | --- |
| `NetDescription` | `src/pormake/nets/net.py` | What a source says: space group, cell, one entry per kind of node and edge |
| `Topology` | `src/pormake/nets/topology.py` | One full unit cell: every node, every edge, and who is joined to whom |

`NetDescription.cell` may be `None`. A few Systre files give no cell; the cell is
then derived such that the edges come as close to unit length as possible.
`Topology.net` is the description a topology was built from. It is `None` for objects
that version 0.2 pickled.

**Periodicity** is the number of directions in which a net repeats. Most nets
have 3. A **layer** such as `hcb` has 2 and repeats along the cell vectors `a`
and `b`. A net that repeats only along `c` has 1; RCSR calls these rods, but they
are nets, not building blocks. The group in the CGD file sets this value unless
the file declares `PERIODICITY`. For example, `GROUP P1` gives a three-dimensional
array even when the bonds connect only along `c`. Add `PERIODICITY 1` to describe
one chain in that cell.

The **coordination number** of a node is the number of edges that meet there. The
**coordination sequence** counts the nodes that are exactly 1, 2, 3, … edges
away. For `pcu` it is 6, 18, 38, 66, 102, …. Different nets rarely
agree in the sequences of all their nodes, which makes them a good fingerprint. The
sum of the first ten shells plus one is called **TD10**.

A description can hold several nets that pass through each other without a common
node, such as the five diamond nets of `dia-c5`. They are called **interpenetrating**,
and their number is `NetDescription.copies`. Coordination sequences do not show it:
they are the same for one net and for five copies of it.

## Slot and type

A **slot** is one place in the unit cell of a net that takes one building block.
Every node and every edge is a slot. Slots are numbered from 0, nodes first, and
these numbers are public: users write `bbs[33] = porphyrin`.

A **node type** is a set of node slots that the space group maps onto each other.
Node types are 0, 1, 2, … in the order of the source.

Edges have two kinds of type:

| Name | Value | Meaning |
| --- | --- | --- |
| **Edge type** | A pair such as `(0, 1)` | The types of the two nodes at its ends |
| **Symmetry edge class** | A negative number such as `-1` | Edges that the space group maps onto each other |

One edge type can contain several symmetry edge classes. `edge_bbs` in
`Builder.build_by_type` accepts both as keys, and the class wins when both match
an edge. `topology.describe(symmetry_edge_type=True)` lists the classes.

The search results of `pormake nets` and `Database.find_topologies` count symmetry
edge classes (`NetSummary.n_edge_types`). The report of `pormake topology` counts
pairs of node types (`Topology.n_edge_types`). For example, `bnn` has two classes,
one within each honeycomb layer and one between layers. Both join nodes of type
0, so there is just one pair, `(0, 0)`.

`Topology` stores all types in the ASE tags of its atoms, node types as numbers
from 0, symmetry edge classes as negative numbers.

On the own net of a crystal these numbers can also describe which slots take
the same unit. Their order is that of the first occurrence in the slots. They
make no claim about the symmetry of the crystal.

**Lowering the symmetry** of a net (`src/pormake/nets/subgroups.py`) removes symmetry
operations but no slots. Slots that were equivalent become independent, so one
type splits into several. Lowering to P1 gives every slot its own type.
`src/pormake/nets/group_names.py` finds the symbol of what is left from the operations
alone.

## Lattice image

A unit cell has neighbors. An edge that leaves the cell ends at a node in the
next one. The **lattice image** is the integer vector `(a, b, c)` that says which
cell the second node is in. An edge is identified by its two nodes *and* this
vector. In `pcu`, all three edges join node 0 to itself, and only the vector
tells them apart:

```python
import pormake as pm

pcu = pm.Database().get_topo("pcu")
for i in pcu.edge_indices:
    first, second, image = pcu.get_edge_ends(i)
    print(int(i), int(first), int(second), image.tolist())
```

```text
1 0 0 [0, 1, 0]
2 0 0 [-1, 0, 0]
3 0 0 [0, 0, 1]
```

## Building block and connection point

A **building block** is a rigid group of atoms with **connection points**. A
connection point is a dummy atom `X` that marks where the next block is attached.
Usually it is bonded to one real atom, its **anchor**. When two blocks are joined,
both `X` atoms disappear and the anchors are bonded.

A point may stand for several bonds to the same neighbor. In a crystal it lies
at the mean of their midpoints. In a [bundled chelate](data-sources.md#two-donors-at-one-point)
the bonds are divided at the covalent radii of the donors before averaging.
`BuildingBlock.holders` lists the atoms on this side of each point, once per bond.
One atom facing several takes them all. With several on both sides, the counts must
agree. Among pairings that preserve the same number of partners, the builder
prefers the one with the smallest sum of squared bond lengths.
Each pair can occur only once. The [file format](data-sources.md#building-block-files)
records every entry.

An `X` without an anchor is an **open end**. The block touches its neighbor there, and no
bond is made. An atom whose neighbor has an open end loses its partner, and a warning says
so. A block may consist of open ends only: as a linker it is a distance, as a node a
**vacancy**.

| Kind | Connection points | Goes on | Bundled names |
| --- | --- | --- | --- |
| Node block | 3 or more | A node slot with the same coordination number | `N1`, `N2`, … |
| Edge block, or **linker** | 2 | An edge slot; `None` leaves the slot empty and joins the nodes directly | `E1`, `E2`, … |

The **local structure** of a slot or block is the set of unit vectors from its
center to its connection points. The **RMSD** compares the two sets after the
best rotation. Values below 0.3 usually give a reasonable structure.

A **permutation** says which connection point of a block belongs to which
neighbor of a slot: `permutation[k]` is the connection point used for the
`k`-th neighbor of the slot. Its meaning therefore depends on the order in which
a slot lists its neighbors, see [architecture.md](architecture.md#invariants).

## Twist

The two connection points of a linker fix its axis. They say nothing about its
rotation around this axis, the **twist**. Two effects decide it where two blocks meet,
at a **joint**. Flat groups prefer to lie in one plane, because this keeps them
conjugated. Atoms on both sides of the joint need room. PORMAKE weighs one against the
other and finds a **preferred angle** between the two planes: 0 degrees for a
carboxylate on a benzene ring, about 40 for two benzene rings, as in biphenyl, and up
to 90 for a carboxylate between two bulky groups. The bonds of a bent linker, for example
an imidazolate, leave it at an angle to the axis, and then the twist also has to continue
the bonds of the nodes.

`info["twist_residuals"]` says how far each joint is from its preferred angle, in
degrees, and `info["max_twist"]` is the largest of these values. 0 means that every
joint has the angle it prefers, not that everything is flat.

A node block can have a similar freedom. A Zn₄O cluster fits an octahedral node
in two ways, which are mirror images. The connection points cannot tell them
apart, but the linkers can.

Two linkers are **equivalent** in a net if an operation of its symmetry maps one edge onto
the other. They are **alike** in a structure if such an operation also maps the atoms of one
onto those of the other. Equivalent linkers cannot always be alike under all operations of the
net: a benzene ring lies on a fourfold axis of `pcu`, but it does not look the same after a
quarter turn. Then a smaller group has to do, in which the axis is only twofold. This is how a
crystal gets a space group that is a subgroup of that of its net.

The **strain** of a structure is the sum of what is wrong with it: twisted, stretched
and bent joints, and overlapping atoms. `Builder` compares structures by it. It has no
physical unit and is not an energy of the material.

In the end the blocks **settle**: all of them move and turn as rigid bodies, and the cell
changes with them, until the strain is least. Before, every linker lies on the straight line
between two nodes. A **bent** linker, such as an imidazolate or the oxygen of a zeolite, has to
leave it, and the nodes turn towards it. A net **folds up** if its blocks can turn together until
the pores are gone, without any strain. Its volume is then not determined by the blocks.

## Defect and cap

Real crystals lack some linkers and clusters. The net keeps all its slots, so each missing
block is replaced by one with the same connection points and hardly any atoms. A **cap**, one
atom or a small group, takes the place of the bond where the neighbor is still there.
Where the neighbor is missing too, the end is open.

Hydrogen is the usual cap. It suits carbon, nitrogen and oxygen, so a carboxylate becomes a
formate. On a metal atom it would be a hydride, and a warning says so. Metal atoms without
a linker mostly bind water, for which there is the block `C_water`. So metal atoms can have a
cap of their own, `metal_cap`. What decides is the atom that the cap is bonded to, not the
block that is missing: a linker between a zinc atom and a carbon atom leaves water on one side
and hydrogen on the other. Tin, lead, bismuth, mercury and their like bind carbon as well. They count as
metal atoms here unless carbon was bonded to them before. Where a linker was cut out
of a crystal in the middle of its bond to a metal, as `dabco` was, the cap keeps the longer
distance. Two water molecules have no room in the place of a linker as short as
`E_oxide`, which is refused, and little in that of `E_imidazolate`, `E_pyrazine` or `dabco`,
where a warning tells of the overlap. The metal atoms do not move to make room.

Such a block remembers the one it `replaces`. `Builder` arranges the whole structure
without defects and exchanges these blocks at the end. So a defect moves nothing but the caps.
Permutations given by the user say how the original linker lies, and the cap goes to
the end that has a neighbor. The same holds for a node of which only some neighbors are
left: which connection points face them, and which of these are metal atoms, is known only when the
structure is arranged. The caps are chosen then. Every cap was made on its own, so two caps in one
slot can overlap, unlike the atoms of any other block.
In a real crystal, the atoms next to a defect relax a little; this is left to the programs
that relax the whole structure.

A finished framework has no stage in which blocks could be exchanged, and it may not lie on the net
any more. There, `remove_blocks` cuts the bonds of the atoms themselves and puts the caps along the
bonds that it cut. Blocks from crystals are cut in the middle of a bond. Where that led from oxygen or
nitrogen to a metal atom, it was longer than a bond to hydrogen, so the cap comes closer. An oxygen or
nitrogen atom that was bonded to several metal atoms gets one cap only, since it can bind no more than
one hydrogen atom instead of them.

When `cap=None` leaves a site open, the returned framework records the severed
bonds by block, local atom and connection point. A later call can cap each surviving
partner even after another removal changes the atom numbers. The original rod
or sheet still identifies which periods have to be capped together. Copying the framework
into a larger cell discards this record. Cap the site before copying or remove
the block in the larger cell. An open site without a record cannot be capped.

A linker can also be a pair of molecules held by **hydrogen bonds**, such as two carboxylic
acids. They are no bonds in `Framework.bonds` nor in the CIF file: simulation programs
take every listed bond for a covalent one and leave out the forces between its atoms, which
are what holds the pair.

## Rod and sheet blocks

A **periodic block** repeats without end. A **rod** repeats in one direction, like
the metal oxide chain of MOF-74. A **sheet** repeats in two, like the layers of a
pillared-layer MOF. One period of it is stored, with its lattice vectors.

A periodic block fills the directions in which it repeats. Seen along these
directions it shrinks to a point, and this point is a node of a net that repeats
in the *other* directions only:

| Material | Block | Net |
| --- | --- | --- |
| MOF-74 | Rod | `hcb`, a layer |
| MIL-53 | Rod | `sql`, a layer |
| Pillared layers | Sheet | `stack()`, a chain with the name `stack` |

One edge of such a net stands for all linkers between two blocks within one period. A net
that is repeated across its layers, such as `sql * (1, 1, 3)`, has a layer for each of
three **periods** of the rods, and each linker has a slot of its own. A chain that is
repeated along `a` and `b` does the same for sheets. The reasons for this model are in
[ADR 0004](../adr/0004-periodic-blocks-as-nodes.md#decision).

Finite blocks may sit on other nodes of the same layer or chain. How many copies of them there
are per period follows from the connection points of the rods.
When taking a crystal apart, copies of the same finite unit held by the same
periodic neighbors through the same joints share one projected vertex. A
bond to the next copy along the rod disappears in projection. In that case
only the full net of blocks retains the bonds.

Rods can also lie on a net that repeats in three directions. A **strand** is a row of its
nodes and edges that goes on without end, and a rod takes the place of a whole strand. In
`etb`, the net of MOF-74 in the literature, each node of the strand stands for one of the
places where linkers hold the rod. Strands may run in different directions.

All of these are a **net of blocks**: a graph whose vertices are blocks, each with its own
lattice vectors along which it repeats (none, one or two), and whose edges are pairs of
connection points. Every framework of rigid blocks is one, which is why a crystal can be built again
without a name for its net. The reasons are in
[ADR 0012](../adr/0012-net-of-blocks.md#decision).

A place where a linker meets a rod or sheet is a **junction**. Its **gap** is the
distance between the two connection points in ångström, and its **bend** is the
angle by which the bond is kinked.

A rod can be **chiral**, which means that it differs from its mirror image. The helix
of MOF-74 is chiral, and the crystal contains both hands. `PeriodicBuilder` therefore
may mirror a rod or sheet, unless it has a **stereocenter**, whose hand is a property
of the molecule. When the usual search fails and the bonds of a whole
finite block are matched to rods, the same rule applies to the finite
nodes and linkers. `mirror=False` keeps every block in its own hand.

## Taking a crystal apart

A **unit** is a part of a crystal between cuts, for example one of its clusters. Equal
units become one building block, made from the copy that is closest to all the others.
Units with three or more connection points are nodes, those with two are linkers.

A **family** groups conformations that can share a type on a known net. The
atoms and connection points must correspond with every bond counted, including
metal–metal bonds and repeated pairs. A tie that keeps two parts of a unit
together cannot take the place of a bond. Bond labels can differ between copies.
For a rod or sheet the placement must also match the images of the bonds in
the two lattices. The length check uses these images after the block turns
into its standard orientation. Different conformations of a rod or sheet
can share a family if the placement preserves every bond image, as for the
indium rods in MIL-68-In. Without such a match they stay separate.
To order families of the same size, the decomposer
compares the bond counts, the sizes of connected groups of metals and the
elements, common neighbors and lengths of the bonds. These comparisons help
assign names. They do not establish that two graphs are equal. Looking up a
name in the catalogue ignores metal–metal bonds because sources use different
radii.

A metal atom that holds nothing but one ligand is a part of this ligand, for example the
one in the middle of a porphyrin. It joins nothing, so the net is the same with and
without it.

A **convention** says where to cut. All answers are right, but they are different nets,
so a result always names its convention:

| Convention | What becomes a vertex |
| --- | --- |
| `blocks` | What the bundled blocks contain: a cluster with the groups that hold its metal atoms, such as carboxylates |
| `single-node` | Every inorganic and every organic unit. Without metal atoms, branch points that a bond between carbon atoms joins count as one molecule |
| `all-node` | Also every branch point inside an organic unit. A system of fused rings is one branch point, so pyrene with four arms has four neighbors |
| `ligand` | Metal atoms or clusters without organic atoms, and whole ligands |
| `points-of-extension` | The places where ligands leave the clusters and rods, and the branch points of the ligands |

The convention decides where to cut before the bonds are counted. Under `blocks`,
a carboxylate, phosphonate or azolate stays with the cluster it holds. The bond
behind the group is cut. If a group holds several clusters, the cuts in its
chelate rings are tried first, as in MOF-74. If that cannot separate the clusters,
the ligand stays whole and the cuts are at the metal atoms, as for a chelating
oxalate or an imidazolate.

All cut bonds between the same two copies of units form one joint. Another copy
in another cell is another neighbor. Two neighbors make a linker and three or
more make a node. With finite blocks each joint has one connection point, whether
the bonds end at a metal atom or at carbon atoms. A framework with rods or sheets
keeps a separate point for each bond because these points also identify periods.
Choose another `convention` to move the cuts.

For two repeating units, a shift by a period of either unit leaves their
joint unchanged up to a translation of the pair. For example, two rods
along the diagonals of a square have periods `(1, 1, 0)` and `(1, -1, 0)`.
A shift of `(2, 0, 0)` adds the two periods and gives the same crossing.
A shift of `(1, 0, 0)` gives a different crossing. Count each crossing
once, whichever way the bonds are listed. Keep the image of each cut bond
for building the crystal again.

In some crystals, single atoms join the metal atoms in as many directions as the framework
repeats in, as in dense oxides and many phosphates. The clusters of `blocks` would never end
there. Then the ligands are cut off whole, and if that is not enough, every metal atom is a
unit, as under `ligand`. A warning says so.

Covalent frameworks are cut at bonds between branch points and linkers. If the two are
fused by a ring, as in COFs with dioxin or pyrazine rings, the ring is opened at the side
of the branch point, and a warning says so.

A **point of extension** is the carbon atom of a carboxylate, the phosphorus atom of a
phosphonate, or an azolate ring. The points of one cluster or rod are neighbors unless a
third one lies between them. Frameworks with rods are usually named this way: MIL-53 is
`sra` and MOF-74 is `etb`. The metal atoms are no vertices, so this convention gives a name
and no blocks. It is an entry of `Decomposition.nets` and no option of `decompose`.

The **own net** of a crystal has its vertices, lengths and angles. The **ideal net** has a
regular geometry and all lengths from the blocks. It is the known net of the same name. If
there is none, or several linkers join the same two nodes, for which a known net has one edge,
the net is drawn from its connections alone: every vertex is at the center of its neighbors,
as in many known nets. `parts.net.is_drawn` and an empty name in the check tell so.

`parts.net.blocks_by_type` first tries the known net or a stack. Units of one
family there can stand for other shapes of the same family. The result lists
the omitted shapes in `replaced`. If no name is known or a type needs different
families, `is_own` is true. Each unit then keeps its shape. Nodes of the same
unit and degree have one type. Edges have the pair of end types, with a
negative class for each linker where the pair alone would be ambiguous.
A direct bond is the default for a pair with no linker on some edges.
To use the crystal's own units and geometry even when a known net fits,
take `parts.net.blocks_on_crystal`. This is the recipe that `parts.write`
saves with the blocks, so reading it needs no catalogue of nets.

Parallel linkers become nodes of degree two. A chain of linkers gets a separate
topology for the recipe, with a node for each linker in the chain. This leaves
the slot of the whole chain in `parts.net.topology` intact.

The net says who is next to whom. To choose which end of a cyanide faces a
metal, the builder first looks for orientations that fit the net about
equally well. If the metal was bonded to N, it prefers the N end even on
a new linker. Among N atoms, it prefers one with the same neighbors inside
the linker. An explicit permutation takes precedence. The log and
`find_doubts` list changes of partner element. A cap or a change of
surroundings alone needs no warning. The comparison counts the elements
bonded to each atom. A metal with two N and two O neighbors has the same
counts whether the N atoms are cis or trans, so an exchange of these
positions can go unreported.

The number of bonds at a joint can change too. An oxygen that was bonded to
one metal atom at a connection point can meet a node with two metal atoms
there and bond to both. Each metal atom then has one neighbor more than in
the crystal, even if all are the same element. A separate message names the
bonds of such joints. Caps and blocks without records are not compared.

The representative copy guides the choice of orientation. Other copies of
the same unit can have different partners. Where the same metal had two C
neighbors in half the copies and two N neighbors in the rest, the builder
checks those proportions. One C and one N at every metal would change bonds
in both directions. If a different net has too few copies to keep the
proportions, any recorded set of neighbors is accepted. Use `parts.build()`
to keep the assignment of every bond in the crystal.

A **proof** consists of five **checks**. The first two say whether the decomposition is
right. The blocks are laid back into the crystal, where they have to hold every atom and bond
once and every atom has to be near its place. The edges of the net are followed through the
crystal from bond to bond, and compared with those of the known net of that name.

The other three build the framework again and tell the largest distance between an atom and
its place in the crystal: on the own net, on the ideal net, and there with the blocks
settled, which is what `Decomposition.build(net="ideal")` returns. The first of them adds the
angles of the joints to the differences between copies, and the second shows what the net
alone predicts. Where a point stands for several bonds, its position alone cannot
tell how a linker leans. On the own net the blocks then settle in the measured
cell. A chiral crystal is not reproduced by its mirror image.

## Framework

A `Framework` (`src/pormake/assembly/framework.py`) is the result: atoms with a cell,
bonds, bond types and `info`, a dictionary that says how the build went. Bond
types follow the block files: `S` single, `D` double, `T` triple, `Q` quadruple, `A` aromatic.

A bond is two atom numbers and a lattice image, which `Framework.bond_images` holds.
Without the image, a bond that leaves the cell would be ambiguous: the nearest copy of
an atom is not always the one it is bonded to.

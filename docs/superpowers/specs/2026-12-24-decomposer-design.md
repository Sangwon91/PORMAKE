# Decomposer: take a crystal apart, prove it, change it

Status: accepted by the maintainer's request of 2026-12-24 ("extend the
decomposer, fix all its problems, and go beyond every decomposer that exists").

## Intent

Given the CIF file of a real framework, PORMAKE says which building blocks it is
made of, on which net, and what else is in the crystal. It then **proves** the answer
by building the structure again from those parts and comparing atom by atom. From
there a user changes a part and builds the new material.

## What exists, and what nobody does

Read from documentation and source on 2026-12-24.

| | moffragmentor | mofstructure | mofbb | AuToGraFS 3.2 | MOFid | CrystalNets |
|---|---|---|---|---|---|---|
| Fragments with connection points | requested | yes | yes | yes | no | no |
| Net identified | Systre | table | no | sequences | Systre | exact |
| Rods / sheets | partly | rods | cut up | rods / sheets analysed only | partly | split by heuristics |
| Interpenetration | no | counted | no | per net | one digit | per net |
| Disorder | no | no | no | opt-in | no | no |
| Counter-ions, missing H reported | no | no | no | no | no | no |
| Rebuilds | no | no | yes | yes | no | no |
| Compares the rebuilt atoms with the crystal | no | no | no | no | no | no |

A review of the field (Glasby et al., Chem. Mater. 2024) names the lack of
verifiability as the open problem and advises to run two programs and compare.

## Goals

1. **Proof.** `verify()` rebuilds the framework from the extracted blocks and the net,
   and reports the largest distance between matching atoms and the change of the cell.
   A result that was not verified says so. See [The five checks](#the-five-checks).
2. **Nothing disappears silently.** Every atom of the file is accounted for: framework,
   coordinated solvent or terminal ligand, free guest, counter-ion, second position of a
   disordered atom, dropped duplicate. Missing hydrogen atoms and an unbalanced charge
   are reported.
3. **All building units.** Finite clusters, rods, sheets, and organic nodes, from one call.
   Rods and sheets come out as `PeriodicBlock`.
4. **Exact net.** The name is given only when the net is isomorphic to the named one, not
   when some invariants agree. Unnamed nets come out as a usable `Topology` and `.cgd`.
   Nets with colliding vertices, layers, chains and interpenetrating copies included.
5. **Every convention.** The same crystal is `rna`, `bpq` or `sra` depending on where one
   cuts (MIL-53). The result states its convention and can list the net under each one.
6. **Recognition.** A unit that equals a bundled building block is named after it.
7. **Editing.** Replace a linker or a node by another block and build the new framework.
8. **Many files.** A folder of CIF files becomes a library of distinct blocks that
   remembers where each came from, with limits per file, and can be continued.

Non-goals: energies, relaxation, predicting whether a new material can be made, porosity.
No new required dependency. RDKit may be used for SMILES if it is installed.

Anti-goals: a plausible answer without a statement of its certainty; rules written for one
material; a guess where the file is ambiguous.

## Public interface

New package `pormake.decomposer`. `pormake.experimental.decomposer` keeps working: its
names stay importable, `MOFDecomposer` keeps its behaviour with the fixes of 0.3 and its
documentation points to the new package.

```python
import pormake as pm

parts = pm.decompose("HKUST-1.cif")          # or ase.Atoms, or a Framework
parts.frameworks                              # a FrameworkNet for each separate framework
parts.net.name                                # "tbo", proven; the net of the first one
parts.nodes, parts.linkers                    # distinct units: block, count, members
parts.nodes[0].block                          # BuildingBlock or PeriodicBlock
parts.nodes[0].known_as                       # "N409", or None
parts.find("N409")                            # units by label or name, all shapes of them
parts.contents                                # what every atom belongs to
parts.set_aside                               # positions of the file that were left out
parts.warnings                                # what is uncertain, in sentences
parts.doubts                                  # which atoms are uncertain, if accepted
proof = parts.verify(seconds=60)              # rebuilds and compares
proof.max_displacement, proof.cell_change
proof.without_twist                           # the same if linkers were turned as they were
print(parts.summary())
parts.write("folder")                         # blocks, net, summary as JSON

new = parts.replace({"E14": db.get_bb("E34")}).build()
new = parts.replace({"E14": e34}).build(net="ideal")   # default: net="crystal"
parts.nets()                                  # the net under every convention

choice = parts.net.blocks_by_type             # a known net and units for its types
pm.Builder().build_by_type(choice.topology, choice.node_bbs, choice.edge_bbs)
parts.net.units_by_slot                       # one unit for each slot of parts.net.topology

library = pm.decomposer.Library("folder")     # blocks of many files
library.add("folder-with-cif-files", seconds=120, gigabytes=2)
```

Options of `decompose`, all by keyword:

| Option | Values, the default first | Meaning |
|---|---|---|
| `convention` | `"blocks"`, `"single-node"`, `"all-node"`, `"ligand"` | See [Conventions](#conventions-for-cutting) |
| `block` | the first with atoms, a name or a number | Data block of the CIF file |
| `bonds` | `"auto"`, `"file"`, `"distances"` | See [Bonds that a file lists](#bonds-that-a-file-lists) |
| `solvent` | `"keep"`, `"remove"` | Neutral molecules that end on a metal atom |
| `hydrogen` | `"report"`, `"add"` | Added only where the shape of a carbon atom defines the place |
| `hydrogen_bonds` | `False`, `True` | See [Hydrogen bonds](#hydrogen-bonds) |
| `ambiguous` | `"raise"`, `"accept"` | What happens when a file leaves the arrangement open |
| `database`, `name` | | Known nets; name of the crystal |

Errors are `DecompositionError` (a `ValueError`) with a sentence that names the cause in
`reason`. If another option gives an answer, it is in `options`, and `str(error)` ends with
the advice to pass it. Notes and warnings hold no advice for Python, because the web page
shows them, too; the docstrings do.

`blocks_by_type` refuses what the types of a net cannot say: several linkers between the
same two nodes, or different units on one type. It tells no more than the types do, so the
builder may turn a block otherwise than in the crystal. `Decomposition.build` knows which
connection point belongs to which neighbor and keeps that.

## Pipeline and modules

| Module | Task |
|---|---|
| `decomposer/crystal.py` | One arrangement of the atoms with bonds `(i, j, image)`. Uses `cif_file.py` (symmetry, occupancies, disorder groups), `disorder.py` and `selection.py` ([choice among alternatives](#disorder)) and `bonding.py` (bonds from distances). |
| `decomposer/contents.py` | Split the periodic graph into frameworks, guests, ions, coordinated solvent; count interpenetrating frameworks. `valence.py` finds charges and missing hydrogen, `hydrogen.py` adds it. |
| `decomposer/ligands.py`, `cutting.py` | Find the groups by which ligands hold metal atoms, and decide which bonds to cut under a convention. Pure graph code. |
| `decomposer/extension.py` | The net of the [points of extension](#points-of-extension). |
| `decomposer/units.py` | Turn atoms and cuts into blocks with connection points and group equal ones, with `matching.py` (graph isomorphism of units). `periods.py` finds the shortest period of rods and sheets, `recognition.py` the bundled block, and `forms.py` tells isomers apart. |
| `decomposer/network.py`, `framework_net.py` | The graph of units and linkers, and what is known about it. |
| `net_identity.py` | Periodic graphs: components, copies, exact isomorphism with known nets, a `Topology` for any graph. Knows nothing of chemistry. |
| `decomposer/rebuild.py`, `rods.py`, `crystal_scaler.py`, `closing.py` | Build again, with finite nodes and with rods or sheets, and [close joints of several bonds](#joints-of-several-bonds). |
| `decomposer/laying_back.py` | Measure the blocks and follow the edges of the net in the crystal, without trust in the modules above. |
| `decomposer/comparison.py`, `movement.py`, `proof.py` | Compare two crystals atom by atom, say which units moved, and draw up the five checks. |
| `decomposer/redesign.py` | Exchange blocks. |
| `decomposer/library.py` | Many files. Each runs in a process of its own (`bounded.py`, shared with the web page). The index (`library_index.py`) notes content, options and version of PORMAKE for each file, so that one library does not mix results of two versions. |
| `decomposer/options.py` | The options and their values, checked once before anything is read. |

`net_identity` knows no chemistry. `cutting` sees elements and bonds, never coordinates.
`rebuild` uses `Builder` and `PeriodicBuilder`. The scaler has a hook,
`Scaler.collect_spokes`, by which the lengths and angles can be given from outside.

`units.py` does not use `periodic_block.cut_blocks`: that function guesses bonds from
distances and takes connections as pairs of atoms, while the bonds of a crystal are known
here and carry their images.

### Interface of `net_identity`

```python
@dataclass(frozen=True)
class PeriodicGraph:
    n_vertices: int
    ends: np.ndarray      # (m, 2)
    images: np.ndarray    # (m, 3): cell of the second end relative to the first
    # Parallel edges and edges from a vertex to its own image are allowed.

def components(graph) -> list[Component]
#   vertices, edges, graph, copies, lattice, cells, periodicity
def identify(graph, nets=None, *, cell=None, positions=None) -> NetIdentity
#   one connected graph; names, certainty, and for each name the vertex and edge slots of
#   its Topology that the vertices and edges correspond to, with cells
def topology_from_graph(graph, cell=None, positions=None, name="unnamed") -> Topology
#   vertex k is slot k, edge k is slot n_vertices + k
```

### Conventions for cutting

| Name | Vertices |
|---|---|
| `"blocks"` (default) | What the bundled blocks use: the cluster keeps the groups that hold the metal atoms (carboxylate, azolate, phosphonate); a cut goes through the single bond that joins such a group to the rest. Linkers with two ends are edges, others nodes. |
| `"single-node"` | Every inorganic and every organic unit is one vertex. Without metal atoms, the units of `"blocks"`; branch points that a bond between carbon atoms joins are one, because covalent frameworks form through bonds to N, O or B |
| `"all-node"` | Branch points inside organic units are vertices of their own |
| `"ligand"` | Cuts at the bonds to the metal atoms; whole ligands |
| `"points-of-extension"` | See [below](#points-of-extension). Only in `nets()`: it names a net and has no blocks |

Principles instead of lists of materials: a group belongs to the cluster if it closes a
short ring with metal atoms or bridges them; a donor that holds one metal atom through a
ring of its own (pyridine) stays with the linker or the cluster as the bundled blocks have
it; a bond is cut only if it is covalent, acyclic after the groups are contracted, and
leads from a cluster to the rest or between branch points. Where the rule has a tie,
the result carries a warning and names both answers.

Metal atoms that neighboring donors of one ring hold (N–N in pyrazolate, triazolate,
tetrazolate) belong to one cluster. If the ring is fused to the rest of the ligand, there is
no bond to cut inside the ligand. Then the bonds between metal and ligand are the cut, and
the metal atoms that lose their only connection stay together by a **tie**: a relation that
units, matching and names respect, but that is no bond of the block. An imidazolate, whose
donors are not neighbors, ties nothing and is a linker between single metal atoms.

Under `"all-node"` a system of fused rings is one branch point. NU-1000 is therefore `csq`,
with the pyrene as a vertex with four neighbors. A review prefers `xly`, with two vertices
of three neighbors in the pyrene. That needs a cut through two or more bonds of a ring
system. Every other cut goes through one bond and gives a part that exists as a block, and
where a fused system with four or more arms would be divided is a matter of taste (into
halves, single rings, or atoms). So the rule stays with what the bonds tell.

A framework without metal atoms is cut at its branch points. Its pores are rings too, so
rings are only taken for parts of a molecule up to 20 atoms. Where that joins everything,
the next smaller limit counts, and a warning says so.

A metal atom that holds nothing but a single ligand, such as the iron atom of a porphyrin,
is an atom of this ligand. So a linker is cut in the same way with and without it, and a
layer of porphyrins counts as a framework without metal atoms.

Some covalent frameworks are ladders, their units are fused through rings such as dioxin or
pyrazine. No bond outside of a ring separates them. Then these rings are opened, at the two
bonds on the side of the branch point, and the two atoms between go with the linker. The
joint consists of two bonds, like that of a carboxylate that was cut at the metal.

A bundled block is named if it has the same atoms, bonds and form as the unit. The form is
what no turn about a single bond changes: the angles at every atom, the sense in which its
neighbors follow each other, and the sides of double bonds. A unit with the same bonds in
another form gets no name but the remark "same bonds as E79 in another form" or "mirror
image of E79". The mirror image of a chiral block has the name only if the crystal
contains both hands. A unit that is turned about its single bonds keeps the name with the
remark "in another conformation". If several blocks fit, the one that lies closest is
named, and among equally close ones that of the main collection (`N…`, `E…`).

### Points of extension

This is the usual way to name frameworks with rods (`sra` for MIL-53, `etb` for MOF-74).
A point is the place at which one ligand holds one cluster: the carbon atom of a
carboxylate, the phosphorus atom of a phosphonate, the middle of two donors that are
neighbors, or a single donor. A single donor that only completes the chelate ring of a group
with more donors is none (the phenolate of MOF-74, with which the net would be `msf`). A
group that holds several clusters by one donor each is one point (an imidazolate; ZIF-8 is
`sod-e`).

Ligands join their points, with a vertex where they branch. The points of a cluster or rod
are joined like the corners of a polyhedron. The literature draws these by eye, so this is
the only convention that needs coordinates: two points are neighbors unless a third one is
closer to both, and the way over it less than 1.64 times as long. The metal atoms could not
replace the distances: around the octahedra of MIL-53 and the tetrahedra of Co-BDP the
points sit at the same metal atoms, but MIL-53 is drawn with four neighbors and Co-BDP with
six. All 12 names in print among the test crystals come out; they would for any factor from
1.60 to 1.68.

### Disorder

Each group of alternatives in the file, and each pair of positions that are too close,
is a condition of an integer program: at most one of them is there. It is solved for the
arrangement whose composition agrees best with the occupancies, whose fragments are
complete, and in which nothing collides. The search has a limit, after which the choice is
made one by one. What still disagrees with the file is a conflict: without
`ambiguous="accept"` the crystal is refused, with it the conflicts come first in the
warnings and in the summary (`doubts`).

Many files list two positions of a molecule in full, as if both were always there. They
show in atoms that are too close, or in atoms with more neighbors than their element can
have. One of the two is left out, with a warning, if both are the same part: the same atoms
with the same bonds, held by the same atoms. Otherwise there is no telling what is wrong
with the file, and that is a conflict, too.

### Bonds that a file lists

`"auto"` uses a list of bonds if it gives their types, as the files of PORMAKE do. Files of
the crystallographic databases list a selection, without types.

The list is compared with the distances. A listed bond stays a bond at any length, because
the joints of a structure that was built can be stretched. A pair that is as close as bonded
atoms but not in the list is one of two things. Either the list has a gap: a single missing
line makes `sql` of a `pcu`, so the bond is added. Or atoms of different blocks collide in a
structure that was built: then one of them already has all its bonds, or both share a
neighbor, and they stay unbonded. In the bundled blocks the listed bonds between atoms other
than metals are those of the distances for all but one of 883 blocks, so a gap is no
matter of taste. Bonds of metal atoms are, and adding them does no harm: the same rule names
the bundled blocks.

`"file"` takes the list as it is. In every case a warning names the pairs for which the two
sources disagree.

### Hydrogen bonds

With `hydrogen_bonds=True`, molecules that make up no framework otherwise are joined through
the hydrogen bonds between N and O. A hydrogen atom with two partners then plays the part of
a metal atom: the groups that hold it belong to the connection. A pair of carboxylic acids
becomes a linker, in the same way as a paddlewheel becomes a node. Without the option, the
error for a crystal of molecules says that they are linked by hydrogen bonds. It is an
option, because nearly every crystal of organic molecules has some.

### Several linkers between the same two nodes

Known nets have at most one edge between two nodes and the same image. For the net of the
crystal, each such linker becomes a vertex with two edges, so it can be built. The ideal net
is refused with this reason, and the summary says which net it is if they count as one edge.

## The five checks

`verify()` answers five questions, because one number would hide where a difference comes
from:

1. **Parts.** Every block is laid back on each of its copies in the crystal. This shows what
   it costs that one copy stands for all. The copy closest to the mean of all is taken.
2. **Net.** Every edge is followed through the crystal from bond to bond. The name is checked
   by a map between all edges of this net and those of the known one.
3. **Own net.** The framework is built on the net of the crystal, whose edges keep the
   lengths and angles that they have there.
4. **Ideal net.** The framework is built on the known net of the same name, with all lengths
   and angles from the blocks. This is where the names alone put the blocks.
5. **Ideal net, blocks settled.** The same, after the blocks moved to where the bonds between
   them fit best. This is what `build(net="ideal")` returns.

Only the first two decide whether blocks and net are right, each for itself. They must be
able to fail, so they believe nothing that was noted when the crystal was taken apart, except
which atom belongs to which: the block is taken as it is now, moved as a rigid body, and
measured. An atom except hydrogen or a connection point more than 0.5 Å from its place, a bond
that is missing, occurs twice or leads into another cell, or a name of another net makes them
fail. The last three say how far PORMAKE gets with the parts, and a failure there is no
verdict on them. The conclusion says for each what was not shown.

A structure that fits only the mirror image of a chiral crystal does not count as the
crystal. `PeriodicBuilder` may mirror rods without a stereocentre, and builds Co-BDP
(P222<sub>1</sub>) that way. Whether the crystal is chiral follows from its symmetry
operations, without hydrogen.

The own net keeps lengths and angles because the scaler assumes that the bond between two
units continues the arm of each. Real joints are bent. With the plain scaler, the cells of
flexible frameworks changed by up to half of their length although blocks and net were
right. After an exchange of blocks, the lengths of the crystal are multiplied by the ratio
of the new and the old wanted length, so that only what was exchanged changes.

The rotation of a linker about its axis follows from neither the blocks nor the net. PORMAKE
chooses it by chemical rules, and a crystal may differ, for example in imidazolates or
anthracene. The checks therefore report a second number, `without_twist`: the largest
distance if every linker were turned as in the crystal. It does not make a check pass.

The atoms are compared twice. First each atom with the one that it came from. If this
fails, every relation between the two lattices is searched without this knowledge, because
an equal framework may have taken another place, for example with exchanged nodes. That
answer counts only if all atoms, hydrogen included, are within 0.5 Å.

Rods and sheets can often be joined in several ways that fit equally well. The one closest
to the crystal is reported, with the number of ways.

### Settling

`Builder.build` lets the blocks settle in the end: it moves them and the cell until the bonds
between them are as straight and as long as they can be. The other checks switch this
off (`settle=False`), because they ask where the parts and the net put the atoms. Settling could
hide a wrong unit, and it moves blocks that are right if the crystal has bonds that no rule
knows: in the rubidium framework ETEPID, whose own net gives the crystal within 0.01 Å, it
moves atoms by 6 Å.

As a prediction it is much better than the plain build. For frameworks without rods and
sheets, atoms within 0.5 Å of the crystal (heavy atoms only):

| Built on | Sample | Plain | Settled |
|---|---|---|---|
| the own net | 23 test crystals | 13 | 20 |
| the known net | 24 test crystals | 12 | 18 |
| the known net | 126 MOFs of CoRE MOF | 25 | 81 |
| the known net | 85 COFs of CURATED COFs | 15 | 46 |

ZIF-8 comes from 3.4 Å to 0.2 Å, NU-1000 on `csq` from 0.4 Å to 0.0 Å. No framework that is
within 0.5 Å without settling is farther away with it. Zinc 2-methylimidazolate with the net
`qtz` is the only test crystal that gets worse, from 1.2 Å to 2.4 Å on its own net.

So a new material settles if it is built on the known net,
`replace(...).build(net="ideal")`. On the net of the crystal nothing settles, since its edges
have the lengths and angles that they are meant to have.

The last check tells the settled result, because a user who builds on the ideal net gets
it. The conclusion mentions it only if it is close to the crystal, and never judges the
blocks and the net by it. It comes last, so that it is the one that is missing if the time is
over. Settling is a search inside of `Builder.build`, which has no argument for a time limit,
so `time_limit.py` sets one around the call.

It is not what `Builder.build` gives with the blocks and the net alone. The proof knows which
connection point of a node belongs to which linker, and the builder has to choose. Of 23
test crystals, 17 come within 0.5 Å with this knowledge and 9 without it: ZIF-8 stays at
2.0 Å, and MOF-801 at 1.0 Å. A structure that settles from another start ends elsewhere.

Rods and sheets do not settle, nor do blocks that are joined by several bonds at a time. The
entry then says so.

### Joints of several bonds

A linker can hold a node by two or more bonds (a chelate, or both oxygen atoms of a
carboxylate under `"ligand"`). For the builder, such a joint is one connection point in the
middle of its bonds. This leaves open how far the node leans and how the linker is turned.
After the build, `closing.py` moves all blocks as rigid bodies until the ends of these bonds
meet. Joints of one bond are left alone: closing them, too, would hide how well the
connection points alone predict the structure, and it does worse for several crystals.

Units of one crystal are one block if they can be laid on each other within 0.3 Å, heavy
atoms only. Two rods that differ by 0.4 Å (MIL-68) are two blocks. Connection points may
be 0.5 Å apart in units with at least four heavy atoms, because a neighbor that is bent
aside moves them although the unit is the same. In smaller units, such as a single metal
atom, they are the shape.

## What the builders would need

Measured with the test crystals. Nothing of this is built here.

**Blocks that keep their hand.** The builder may use the mirror image of a block that nearly
equals it, if that suits the neighbors better. For blocks from a crystal this question is
answered, so `rebuild.py` overrides `Builder._arrange_nodes` and forbids it for every node
whose permutation is given. A public way would be to let `mirror` also take the slots whose
blocks are to be mirrored:

```python
Builder().build(topology, blocks, permutations=permutations, mirror=())   # none
again = Builder().build(topology, blocks, permutations=framework.info["permutations"],
                        mirror=framework.info["mirrored"])                # as before
```

`True` and `False` keep their meaning. `info["mirrored"]` lists chiral blocks only and would
have to list all that were mirrored. Then any framework could be built again from its `info`,
and the override could go. To take given permutations as a sign that nothing may be mirrored
would be simpler, but wrong: they do not say that the builder had mirrored a block.

**A given rotation of linkers.** `Builder.build` and `PeriodicBuilder.build` should accept
one rotation for each edge slot. A bare angle is not enough, because it has no zero: a
linker has no mark, and the slot of a net has only an axis. What defines it are two
directions, one of the block and one of the net:

```python
Builder().build(topology, blocks, directions={slot: (in_block, in_net)})
```

`in_block` is a vector in the coordinates of the block, `in_net` one in fractional
coordinates of the net, like the positions of its slots. The linker is turned about the
line between its two connection points until the parts of both vectors across this line
point the same way. That is one angle for each slot, it survives a change of the cell and
of the node, and a slot without an entry is turned by the present rules. For a user who
thinks in angles, `angles={slot: degrees}` could count from where the present rules put the
linker. The decomposer has both vectors: the normal of the best plane through the linker,
in the block and in the crystal. Without this, ZIF-8 is off by 3.4 Å, COF-320 by 3.2 Å and
SCU-100 by 2.3 Å (heavy atoms), and by 0.3 Å, 1.2 Å and 0.9 Å with every linker turned as
in the crystal. Settling finds the rotations of these three, but not where both sides of a
linker suit its neighbors equally well: then neither the blocks nor the net decide.

**Directions of the arms of a node.** The builder turns a node until its connection points
face the neighboring nodes. In a net with straight linkers this is right. A fumarate leaves
the cluster of MOF-801 beside the line to the next cluster, so every cluster comes out turned
by 7° and the atoms are off by 0.66 Å. Settling turns it back, to 0.02 Å. To place it at
once, the builder would need, for every pair of a node slot and an edge slot, the direction in which
the arm leaves, which the net of a crystal could carry.

**Rods that linkers wrap around.** `PeriodicBuilder` pairs the connection points of a rod
with linkers by their direction from the axis. In STA-12 the arms leave the rod sideways and
the pairs come out wrong, so it says that the distances do not occur in the blocks. The
decomposer knows the pairs and could give them.

## Verification

- Every framework built by PORMAKE from random bundled blocks must decompose into the same
  blocks on the same net (round trip from the other side).
- Real crystals with known answers, collected independently of the code from the
  literature and the Crystallography Open Database: `tests/data/crystals/`.
- The result must not depend on the choice of cell (supercell, primitive, sheared), on the
  order of atoms, or on a shift of the origin.
- `verify()` on real crystals: displacement below 0.5 Å where the blocks are rigid; larger
  values must be explained in the report, not hidden.

## Limits

Every search has a bound on its steps. `verify(seconds)` stops at a limit, 60 s by default,
and says which of its checks it gave up; the parts and the net, which it tells first, are not
affected. `Library` also limits time and memory for each file, and reports a file that
exceeds them.

The balance of charges is only a warning, and only if no reading of the bonds balances: a
ligand that can be written as an aromatic anion or as a neutral quinone counts as both, and
an amine without hydrogen atoms as amide, amine or ammonium. Nothing is said if the
arrangement of the atoms is uncertain.

Refused with a reason: crystals of separate molecules; frameworks whose metal atoms are
joined through single atoms in every direction in which they repeat; files that leave the
arrangement of the framework open.

Taken apart but not built again: chains, rods that cross, and rods together with finite
nodes or sheets, because `PeriodicBuilder` has no such frameworks.

Open: a framework with defects is taken apart and built again correctly, but a net with gaps
is not recognised as the known net without them. By chance it can be another known net: MOF-5
in a doubled cell without one linker is `fsg`, proven. A warning names clusters that differ
from others by nothing but hydrogen atoms and fewer connection points.

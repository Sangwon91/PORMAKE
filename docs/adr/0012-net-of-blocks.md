# Build frameworks with rods in any direction from a net of blocks

| | |
| --- | --- |
| Number | 0012 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-26 |
| Decider | The owner of the project |
| Source | A request of the owner: no limit on the directions of rods and sheets, and finite nodes next to them |

## Context

[ADR 0004](0004-periodic-blocks-as-nodes.md) shrinks every rod to a point. What remains is a net
that repeats in the directions which the rods leave open. This needs one set of directions for all
blocks: rods that cross have none, and a cluster or a linker with three connection points leaves
three directions open where a rod leaves two.

Such frameworks are common. Of the first 1115 crystals of CoRE MOF 2019, 201 have rods alone, 55
rods and finite nodes, 7 rods in different directions, 48 sheets alone, and 1 each has sheets with
finite nodes or with rods.

The decomposer already describes all of them: fragments, each with the lattice vectors along
which it repeats, and the bonds between them with their lattice translations.

## Decision

**The model is a net of blocks.** It is a graph that repeats in the three directions of the crystal.
Each vertex is a block with its own directions of repetition: none, one or two lattice vectors of
the crystal, as integers. Each edge is a pair of connection points and a lattice translation. A
linker is a block like any other.

- **The unknowns** are the cell, and the place and the turn of every block.
- **Every joint** wants its two connection points to meet and its bonds to be in line, with the
  weights that settling has.
- **Every rod and sheet** adds the condition that its period, turned with it, is the lattice vector
  that it runs along. It is a term of its own with a weight so large that nothing else can move it
  noticeably.
- **The bonds are input, not result.** They follow from the graph, so they are exact however the
  blocks lie, and a bad fit shows as a gap or a bend, which is refused.

`RigidBlocks`, which settles finite blocks, gets this condition and does the rest unchanged.

**There are three ways to get such a net**, and one solver behind them:

1. *From a crystal.* The decomposer has the graph, so `build`, `verify` and `replace` always use it
   for rods and sheets. `verify` starts from the bonds alone. If the result is not the crystal, it runs the
   search for parallel rods, and as a last resort starts from the places in the crystal, which
   the proof then says.
2. *From a layer or a chain*, as today, with finite blocks on some of its nodes. The graph is not
   complete: which connection point meets which, and how far the blocks are shifted along the
   rods, is searched for.
3. *From a net in three directions* whose nodes are points of extension, such as `sra`. A whole
   rod takes the place of a strand of nodes and of the edges between them. The user says it by
   giving the rod for these nodes and edges.

`PeriodicBuilder` stays the only entrance. With parallel rods or sheets alone it goes the old way
and gives the old structures.

## Trade-off

**For:** One model holds all cases, and no case needs a rule of its own for the directions. A rod on
the strand of a known net gives such frameworks the names of the literature.

**Against:** There are two ways to build parallel rods. The old one searches for arrangements that
the new one is told. The solver finds the nearest arrangement to its start, so a poor start can
end in a worse one. Where rods can move apart without strain, as in MIL-47, the bonds leave a length
open, and a start from the bonds alone gives another one than the crystal has (by 1.3 %).

## Alternatives

| Alternative | Why not |
| --- | --- |
| Cut the rod into pieces for the nodes of a net such as `etb` | Tried for ADR 0004. The pieces do not determine the shape. A whole rod over the strand does not have this problem |
| Use the layer net for everything and give rods in other directions as sheets | Two rods that cross do not form a sheet unless they are bonded to each other |
| Take the cell and the turns of the rods as the only unknowns, and lay linkers between them as `PeriodicBuilder` does | A linker with three ends is not laid between two blocks. It would be a second kind of node with rules of its own |
| Satisfy the period exactly in every step, with fewer unknowns | The six products of the lattice vectors obey it linearly, but the turns of the blocks do not, and two rods whose periods differ by 1 % would have no solution at all |
| Replace the search for parallel rods as well | It finds up to 48 arrangements of blocks whose bonds are not known, which users rely on. Its results would change |

## Consequences

- `shrink` no longer decides what can be built, only what has a net of points.
- Frameworks of rods that were refused for other reasons, such as different linkers between the same
  two rods, can be built from their crystal as well.
- On 410 crystals that were not used in the development, 406 were built with the right bonds, see
  [verification.md](../handbook/verification.md#rods-and-sheets-in-all-directions).
- Of 60 crystals with parallel rods or sheets alone, `verify` reproduces 53 instead of 36, in a fourth of
  the time, and none is lost.
- A finite block has to find its neighbors in the net. A unit that a sheet holds at its own height, in a
  hole of it, has no place on a chain, and can only be built from its crystal.
- A web page can offer the third way with a net, a rod and the edges that the rod takes.

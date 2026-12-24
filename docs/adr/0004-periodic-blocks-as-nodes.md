# Treat rods and sheets as nodes of a net that repeats in fewer directions

| | |
| --- | --- |
| Number | 0004 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of periodic blocks](../superpowers/specs/2026-12-24-periodic-blocks-design.md); commits `8fa7e13`, `85df507`, `50f04e1` |

## Context

A building block of PORMAKE sits on a point of the net. The metal oxide chains of
MOF-74 and MIL-53 have no end, and neither have the layers of pillared-layer MOFs.
There is no single point to put them on.

The usual description in the literature marks points along the chain, called points of
extension, and connects them to a net that repeats in three directions: `etb` for
MOF-74, `sra` for MIL-53.

## Decision

A block that repeats in *d* directions is one node of a net that repeats in the
other 3 − *d* directions: a rod is a node of a layer, and a sheet is a node of a
chain.

`PeriodicBuilder` joins such blocks. It searches for orientations whose connection
points face each other and refines cell, positions and rod rotation by least squares.
The blocks stay rigid.

## Trade-off

**For:** The user supplies one period of the real rod. MOF-74 and
Zn2(bdc)2(dabco), taken apart and built again, have the bonds, symmetry and cell of the
experiment. This shows that the arrangement is found, not that cells are predicted,
because the blocks come from the same crystals. MIL-53 with an ideal benzene ring has
the right bonds and symmetry, but the cell length *c* is 13.29 instead of 12.82
ångström. Blocks that do not fit give an error with the gap and the bend in numbers.

**Against:** The net has another name than in the literature: `hcb` instead of `etb`
for MOF-74. The builder shares little code with `Builder`. All rods in a structure
are parallel, and finite nodes cannot be mixed with them.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Points of extension on `etb` or `sra` with the existing `Builder` | Tried for MOF-74 with all nine ways to cut the rod into pieces with three connections. Every build succeeded with an RMSD of 0.15 or less, and none was right: the cell length *a* was 30 to 45 ångström instead of 36.0, and *c* was 0.1 to 15 instead of 6.8. In MIL-53, two metal atoms belong to four carboxylates, so no group of atoms belongs to one point |
| A CIF file as the format of periodic blocks | It cannot say in which directions a block repeats, and has no agreed way to mark connection points |

## Consequences

- `Topology` holds nets that repeat in one or two directions. The same objects serve
  layers of covalent organic frameworks.
- Rods that are not parallel, as in some MOFs with crossed chains, need another model.
- A rod can be a helix, and MOF-74 contains both hands. The builder therefore may mirror
  a rod or sheet, except one with a stereocentre, and reports it.
- Nine rods, sheets and linkers, cut from published crystals, come with the package.
  `cut_blocks` makes others from a crystal structure.

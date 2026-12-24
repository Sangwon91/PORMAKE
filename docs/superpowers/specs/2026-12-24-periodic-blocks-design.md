# Rods and sheets as building blocks

Status: implemented. Covers ROADMAP item 4.

## Problem

A building block sits on a point of the net. The metal oxide chains of MOF-74 and
MIL-53 and the layers of pillared-layer MOFs are infinite and have no such point.

## Choice: shrink the block to a point

A block that repeats in `d` directions fills these directions by itself.
Shrink each such block to a point, and a net that repeats in the other
`3 - d` directions remains:

| Material | Block | Net |
| --- | --- | --- |
| MOF-74 | rod | `hcb` layer |
| MIL-53, MIL-47 | rod | `sql` layer |
| MIL-68 | rod | `kgm` layer |
| pillared layers | sheet | `stack()`, a chain |

`Topology` holds nets of periodicity 1 and 2 already and needed no change. One
edge of the net stands for *all* linkers between two blocks, as many per period
as connection points face each other.

The usual description in reticular chemistry puts points of extension on a
3-periodic net instead (`etb` for MOF-74, `sra` for MIL-53):

| | Rod as a node (chosen) | Points of extension |
| --- | --- | --- |
| User supplies | one period of the rod | a finite fragment per point, cut through the metal oxide |
| MOF-74 | bonds, symmetry and cell of the experiment | a fragment binds to others at 1 and 2 steps along the rod, `etb` offers 1 only |
| MIL-53 | bonds and symmetry of the experiment, c is 3.7 % too long | 2 Al per period belong to 4 carboxylates, so no set of atoms belongs to one point of `sra` |
| Reuse | net, linkers, `Framework`; own fit | all of `Builder` |
| Failure | error with gap and bend, or a report per junction | silent, see below |

`Builder` was run on `etb` with all 9 ways to cut the Zn-MOF-74 rod into
3-connected fragments. Every build succeeds with an RMSD of 0.15 angstrom or
less, but none is right: a = 30-45 and c = 0.1-15 angstrom instead of 36.0 and
6.8. A rod is rigid, and cutting it throws away the geometry that decides
how it fits. For `sra` the sharing of the metals already rules it out, so it was
not built.

## How it works

1. **Common period.** Blocks are repeated (up to 4 times) and stretched by up
   to 2 % until their periods agree. More raises an error.
2. **Orientations.** Rods: as is, turned over, mirrored and both, each turned
   about its axis in steps of 5 degrees; the refinement finds the exact angle.
   Sheets: the symmetry operations of their lattice, each face up or down.
   Copies under the block's own symmetry are dropped. See below for mirror
   images.
3. **Joints.** With `x`, `u` the position and outward bond direction of a
   connection point and `x'`, `u'` those of its partner, a joint costs
   `|x - x'|^2 + b^2 |u + u'|^2`, `b = 0.5` angstrom. The pose of a linker
   that minimizes it is a Kabsch superposition with the directions as extra
   points. A straight linker is free to turn about its axis. It takes the angle
   that makes the planes at its ends coplanar without bending the bonds there: a
   plane at angle `t` counts as `exp(2it)`, a bond as `exp(it)`. Linkers between
   two blocks belong together if they ask for the same displacement modulo the
   period. While the blocks may still move apart, only the two bond directions
   count. If these lie in one line, a linker may turn about it, and all turns
   that are equally good are tried: both that make planes coplanar, or two along
   the period if there are none.
4. **Search.** Orientations and joints (up to 4 per pair of orientations) are
   combined node by node, keeping the 300 best partial choices. Loops of the net
   fix the integer shifts along the rods and the cell, by linear least squares.
   If a linker has an offset between its bonds, as a zigzag has, one block moves
   around the other when it turns. For these the search runs a second time with
   the linkers at right angles to the coplanar position, where there is often
   more room.
5. **Refinement.** The 48 best are refined by nonlinear least squares over the
   free cell vectors, the positions, the rotation of the rods and that of every
   linker, with exact derivatives. Blocks and linkers stay rigid. A small weight
   on the twist decides between equal fits; for straight linkers it is part of the
   least squares problem. A weak pull towards the start (`3e-4` angstrom per
   angstrom) picks the nearest point where a whole range fits equally well.
   Symmetry makes many copies of each arrangement. If misfit and volume of two
   agree, their atoms are compared: they are copies if a rotation or reflection
   that maps one lattice onto the other also maps all atoms, those of the
   linkers included, to within 0.05 angstrom.
6. **Room.** If atoms overlap, all straight linkers are turned about their
   axes by the smallest common angle (steps of 15 degrees) that prevents it, in
   the sense that fits better. Atoms within one rod, sheet or linker do not
   count, because blocks are rigid: a linker may be a pair of acids with hydrogen
   bonds. Those of its periodic images do.
   Where this is not enough, bent linkers are turned, too, about the line between
   their two connection points. This bends their joints, so of all angles that
   make enough room while every joint still holds, the one with the smallest
   misfit is taken (steps of 5 degrees, then of 1). If all arrangements overlap
   without it, it must cost less than the overlap of the best one, with the weights
   of the finite builder; otherwise the linkers stay as they are.
7. **Order.** Arrangements without overlap come before those with it. Among them,
   those without gaps and bends (misfit up to `1e-4`) come first, whatever their
   twist, and the others follow by gaps, bends and twists together. One whose
   joints were bent on purpose comes after every other that is as good by gaps and
   bends alone or together with the twists. Of equal ones, the one with more room
   comes first, then the denser one.

**Ties.** Blocks are symmetric, so many choices are equally good, and rounding
errors, which differ between OpenBLAS and Accelerate, would pick one. Every
decision treats numbers as equal that differ by less than a tolerance, then goes
by the next criterion, and at last by the order of the atoms in the files.
Numbers are not rounded before they are compared, as this only moves the problem to
the edges between rounded values.

The result is a `Framework`. `info` holds the gap, bend and twist of every
junction, their maxima, the closest contact, the strain of every block, and
`max_rmsd`, `mean_rmsd` and `relax_obj` as in `Builder`. Gaps above 0.5
angstrom or bends above 30 degrees are refused with the numbers in the message.
A log message tells of overlap that remains (`min_contact` below 0.75), of bends
above 10 degrees, of another arrangement that fits as well as the one returned by
`build`, and of mirror images.

## Mirror images

The rod of MOF-74 is a helix, and its crystal contains both hands. Rods therefore
have to be mirrored to build it, although the block differs from its mirror
image. An enantiopure ligand on the rod must keep its hand. So by default
(`mirror=None`) blocks with a stereocenter are never mirrored and all others may
be. Stereocenters are C, Si, P and S atoms with four different substituents.
Substituents that differ only in their bonds to metal atoms count as equal, because
these bonds rearrange: phosphonate MOFs with the rods of MOF-74 (STA-12) contain both
hands, too. If a stereocenter excludes a mirror image, a log message names it.
`mirror=True` and `mirror=False` override this. `info["mirrored"]` lists the nodes
that hold the mirror image of a block that differs from it. Linkers are never
mirrored.

## File format

Extended XYZ, with the bond list all block files of the package have:
`Lattice="..."` and `pbc="F F T"` (rod along the third vector) or `"T T F"`
(sheet in the first two), `source=` and `note=`. `X` atoms mark connection
points. A bond joins the nearest images of its atoms. CIF was dropped: it cannot
say in which directions a block repeats, and has no agreed place for `X`.
`cut_blocks` makes blocks from a crystal and a list of bonds to cut; finite units
become ordinary building blocks.

## Proof

Rods, sheets and linkers were cut from published crystals (COD, public domain)
and put together again. The first three rows have a bond graph isomorphic to the
experiment, without the H atoms of MIL-53, which are not in the entry, and the
CH2 groups of dabco, which are disordered. Bonds found by distance equal the
stored ones in every row. Cell lengths a, (b,) c in angstrom. The tests allow
0.01 for MOF-74 and Zn2(bdc)2(dabco), 4 % for b and c of MIL-53, and 2 % for the
predictions in rows 4 and 5.

**The cell lengths in the first three rows are not predictions.** Block and linker
come from the same crystal, so for MOF-74 and the dabco material the lengths only
show that nothing is lost by cutting and joining. Those of MIL-53 differ because
an ideal ring replaces the linker; with the ring of the crystal they agree to
0.003 angstrom. What these rows predict is the arrangement: which way each rod is
turned, which hand it has, and how far it is shifted. The cells in rows 4 to 8 are
predictions, except for the period of the block.

| Material | Space group | Built | Experiment |
| --- | --- | --- | --- |
| Zn-MOF-74 | R-3 | 25.929, 6.796 | 25.929, 6.796 |
| MIL-53(Al), ideal ring | Imma | 6.629, 16.705, 13.291 | 6.629, 16.740, 12.817 |
| Zn2(bdc)2(dabco) | Pmm2 | 10.940, 9.615 | 10.940, 9.614 |
| Zn-IRMOF-74, two rings | R-3 | 35.965, 6.796 | 36.594, 6.719 (COD 1547804) |
| Zn2(dobpdc), 2nd arrangement, or `mirror=False` | P3_121 | 21.664, 6.796 | 21.598, 6.907 (COD 1567635) |
| Zn-IRMOF-74 + `phenylene` | R-3 | 45.779, 6.796 | - |
| MIL-53(Al) + `E34` | Imma | 6.629, 23.619, 18.679 | - |
| Zn2(bdc)2 with bipyridine + `E14` | Cmmm | 15.471, 15.471, 18.385 | - |

Zn2(bdc)2(dabco) is P4/mmm in experiment because of that disorder; so is the
built one without the CH2 groups. In rows 4 and 5, the rod comes from Zn-MOF-74
and the experiment is another crystal. The last three have longer linkers.

## Limits

- Rods are parallel, and finite nodes do not mix with rods or sheets. One edge
  slot holds one kind of linker.
- Blocks are rigid. The angle between the walls of MIL-53, which "breathes",
  is set by the ideal angles of the blocks (c is 3.7 % off above).
- Several arrangements may fit equally well: Zn2(dobpdc) crystallizes in the one
  ranked second. `build` says so and `build_all` returns all that were found, at
  most 48. The search is not exhaustive. A linker with two different ends is tried
  in one direction only.
- Handedness without a stereocenter, as in binaphthyl, is not recognized. Such
  blocks need `mirror=False`. An acid proton counts as a difference between
  substituents, so a protonated phosphinate may need `mirror=True`.
- Bent linkers often fit in a continuum of ways, of which one is returned, and
  bulky ones overlap at the short period of a rod. Of 55 database linkers (every
  fourth) in 3 hosts, 140 of 165 builds are free of overlap, 9 overlap and 16 are
  refused. Of the 149 that are built, 27 have a bend above 10 degrees and 84 have
  another arrangement that fits as well.
- Making room bends joints up to the limit of 30 degrees, for instance by 18 for the linker
  E212 between sheets. All linkers turn by the same angle, and neither the rods nor
  the cell give way.
- An arrangement without bends comes first even if its planes are far from
  coplanar. With E81 between rods of Zn-IRMOF-74, `build` returns a twist of 82
  degrees and no bend; a later one has 20 degrees and bends of 10.
- All 149 lists of arrangements are the same with OpenBLAS and Accelerate, and with
  inputs that are off by 1e-12 angstrom. Listing the atoms
  in another order, or turning a rod in its file, may pick another arrangement
  that fits equally well, has the same closest contact to 1 % and the same density.
  Bent linkers that fit over a wide range may end up elsewhere in it.

## Tried and dropped

Numbers of builds free of overlap in this list still count contacts inside linkers,
which hide 6 more of the 165.

- *Only the best joint per pair of orientations.* It can be incompatible with the
  rest of the net: with 4, 16 of 66 builds on `kgm` and `sql` got better and 4
  worse.
- *Comparing misfit and volume only to find copies.* Crossed and parallel sheets,
  or linkers with their substituents on different sides, counted as one.
- *Refining gaps and bends only, and turning the planes afterwards.* A linker
  whose bonds miss its axis by 3 degrees then fits in a continuum of ways, and the
  one that was found was not the crystal.
- *Coplanar linkers in every case.* Only 78 of the 165 builds above are free of
  overlap then.
- *Turning only straight linkers.* 119 of these builds are free of overlap then.
- *Joints bent on purpose always last.* With E54 between rods of Zn-IRMOF-74, `build`
  returned bends of 11 degrees, although 3 degrees make room in another
  arrangement. This and the next two were compared with all 219 linkers in the 3
  hosts; the order above changes 10 of these 657 builds.
- *One order by gaps, bends and twists together.* It changes 45, all to joints bent on
  purpose, and trades bends for twists: with E85 in MIL-53, 11 degrees of bend
  replace none, because the twist falls from 90 to 19 degrees.
- *One order by gaps and bends alone.* It changes 25, and some gain next to nothing:
  with E68, the bend falls from 5.8 to 5.6 degrees and the twist rises from 11 to
  57.
- *Turning bent linkers whenever that makes enough room.* E119 between rods of
  Zn-IRMOF-74 was bent by 23 degrees to raise its closest contact from 0.746 to
  0.76 of the van der Waals distance.
- *Finding the rotation of each linker anew in every step of the refinement.* It
  saves variables, but the misfit has a kink where the connection points lie in one
  line, and rounding errors choose the way down from there.
- *Refining the 16 best only.* Too few once the turns of the linkers are listed.
- *Turning linkers without regard to the direction of their edge.* The frameworks
  lost the threefold axis of the rods.
- *An analytic best angle for every rod orientation.* No gain over the grid once
  the refinement turns the rods.

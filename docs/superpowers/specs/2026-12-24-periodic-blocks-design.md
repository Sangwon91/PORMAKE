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
| MOF-74 | equals experiment | a fragment binds to others at 1 and 2 steps along the rod, `etb` offers 1 only |
| MIL-53 | equals experiment | 2 Al per period belong to 4 carboxylates, so no set of atoms belongs to one point of `sra` |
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
   Copies under the block's own symmetry are dropped.
3. **Joints.** With `x`, `u` the position and outward bond direction of a
   connection point and `x'`, `u'` those of its partner, a joint costs
   `|x - x'|^2 + b^2 |u + u'|^2`, `b = 0.5` angstrom. The pose of a linker
   that minimizes it is a Kabsch superposition with the directions as extra
   points. Where a straight linker is free to turn about its axis, the planes
   that meet at its ends are made coplanar: a plane at angle `t` counts as
   `exp(2it)`, so that the best angle is a mean. Linkers between two blocks
   belong together if they ask for the same displacement modulo the period.
4. **Search.** Orientations and joints (up to 4 per pair of orientations) are
   combined node by node, keeping the 300 best partial choices. Loops of the net
   fix the integer shifts along the rods and the cell, by linear least squares.
5. **Refinement.** The 16 best are refined by nonlinear least squares over the
   free cell vectors, the positions, and the rotation of the rods. Blocks and
   linkers stay rigid. A small weight on the twist decides between equal fits.
   Symmetry makes many copies of each arrangement; those with the same misfit and
   volume count once.
6. **Room.** If atoms overlap, all straight linkers are turned about their
   axes by the smallest common angle (steps of 15 degrees) that prevents it.
   Arrangements that still overlap are ranked behind all others.

The result is a `Framework`. `info` holds the gap, bend and twist of every
junction, their maxima, the closest contact, the strain of every block, and
`max_rmsd`, `mean_rmsd` and `relax_obj` as in `Builder`. Gaps above 0.5
angstrom or bends above 30 degrees are refused with the numbers in the message.
Overlap that remains is logged and reported as `min_contact`.

## File format

Extended XYZ, with the bond list all block files of the package have:
`Lattice="..."` and `pbc="F F T"` (rod along the third vector) or `"T T F"`
(sheet in the first two), `source=` and `note=`. `X` atoms mark connection
points. A bond joins the nearest images of its atoms. CIF was dropped: it cannot
say in which directions a block repeats, and has no agreed place for `X`.
`cut_blocks` makes blocks from a crystal and a list of bonds to cut.

## Proof

Rods, sheets and linkers were cut from published crystals (COD, public domain)
and put together again. The first three rows have a bond graph isomorphic to the
experiment, without the H atoms of MIL-53, which are not in the entry, and the
CH2 groups of dabco, which are disordered. Bonds found by distance equal the
stored ones in every row. Cell lengths a, (b,) c in angstrom. The tests allow
0.01 for MOF-74 and Zn2(bdc)2(dabco), 4 % for b and c of MIL-53, and 2 % for the
predictions in rows 4 and 5.

| Material | Space group | Built | Experiment |
| --- | --- | --- | --- |
| Zn-MOF-74 | R-3 | 25.929, 6.796 | 25.929, 6.796 |
| MIL-53(Al), ideal ring | Imma | 6.629, 16.695, 13.303 | 6.629, 16.740, 12.817 |
| Zn2(bdc)2(dabco) | Pmm2 | 10.940, 9.615 | 10.940, 9.614 |
| Zn-IRMOF-74, two rings | R-3 | 35.965, 6.796 | 36.594, 6.719 (COD 1547804) |
| Zn2(dobpdc), 2nd arrangement | P3_121 | 21.664, 6.796 | 21.598, 6.907 (COD 1567635) |
| Zn-IRMOF-74 + `phenylene` | R-3 | 45.781, 6.796 | - |
| MIL-53(Al) + `E34` | Imma | 6.629, 24.434, 19.346 | - |
| Zn2(bdc)2 with bipyridine + `E14` | Cmmm | 15.471, 15.471, 18.667 | - |

Zn2(bdc)2(dabco) is P4/mmm in experiment because of that disorder; so is the
built one without the CH2 groups. In rows 4 and 5, the rod comes from Zn-MOF-74
and the experiment is another crystal. The last three have longer linkers.

## Limits

- Rods are parallel, and finite nodes do not mix with rods or sheets. One edge
  slot holds one kind of linker.
- Blocks are rigid. The angle between the walls of MIL-53, which "breathes",
  is set by the ideal angles of the blocks (c is 3.8 % off above).
- Several arrangements may fit equally well: Zn2(dobpdc) crystallizes in the one
  ranked second. `build_all` returns all that were found. The search is not
  exhaustive.
- Bent linkers often fit in a continuum of ways, of which one is returned, and
  bulky ones overlap at the short period of a rod. Of 55 database linkers (every
  fourth) in 3 hosts, 105 of 165 builds are free of overlap, 46 overlap, which is
  logged, and 14 are refused.

## Tried and dropped

- *Only the best joint per pair of orientations.* It can be incompatible with the
  rest of the net: with 4, 16 of 66 builds on `kgm` and `sql` got better and 4
  worse.
- *Coplanar linkers in every case.* Only 76 of the 165 builds above are free of
  overlap then.
- *Turning linkers without regard to the direction of their edge.* The frameworks
  lost the threefold axis of the rods.
- *An analytic best angle for every rod orientation.* No gain over the grid once
  the refinement turns the rods.

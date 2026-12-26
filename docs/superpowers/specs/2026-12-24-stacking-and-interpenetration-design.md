# Stacked layers and interpenetrated frameworks

Status: decided on 2026-12-24. The owner gave a full mandate, so there is no approval step per stage.

## Why

The builder returns one framework in one arrangement: layers lie right above each other, and a three-dimensional net
stands alone in its cell. Many real materials differ from that only by how equal pieces are packed. Two-dimensional COFs
are slipped or staggered. MOFs and COFs with long linkers interpenetrate: MOF-5 exists with one and with two nets,
COF-300 with five, COF-320 with nine. Today the user has to move the pieces by hand.

## Goals

- Stack the layers of a finished framework in the ways that are used for 2D COFs, or with offsets given by the user.
- Put several copies of a finished framework into each other, and tell how many have room.
- Every bond, charge and periodic image stays right, and so does everything in `info`.

## Not goals

- Energies or predictions of which packing is observed. The rules below are geometric and say so.
- Deforming the framework. A real interpenetrated net may be stretched compared with the single one.
- Making layers that interpenetrate each other, as in 2D to 2D parallel entanglement. Layers that are interlocked already
  are stacked as one unit; layers in different planes are refused with a reason.

## Decision

A new module `packing.py` with functions that take a finished `Framework` and return a new one. The input is not changed.

| Approach | Result |
| --- | --- |
| **Functions on finished frameworks (chosen)** | Works with both builders and with edited or relaxed structures. The builders stay as they are |
| Options of `Builder.build` | Both builders would need them, and every new packing would mean building again |
| Changing the net before the build | Exact for the nets that RCSR lists, such as `dia-c5`, and possible today. It cannot answer how many copies have room, because atoms are not known yet |

### Layers

`stack_layers(framework, stacking, *, slip=1.7, direction=None, spacing=None)`

`stacking` is a name or a sequence of offsets, each from one layer to the next, in fractions of the two repeating cell
vectors. There are as many layers as offsets; the last one leads into the next cell, so `[(1/3, 2/3)]` is `abc` in `hcb`.

| Name | Layers per cell | Offset from one layer to the next |
| --- | --- | --- |
| `"eclipsed"` | 1 | none |
| `"inclined"` | 1, in a slanted cell | `slip` angstrom, always the same way |
| `"serrated"` | 2 | `slip` angstrom, back and forth |
| `"staggered"` | 2 | puts a node above the middle of the largest pore, and back |
| `"abc"` | 1, in a slanted cell | the same offset, always the same way |

- The middle of the pore is the point of the layer plane that is farthest from all projected atoms. The node is one of
  the type with the most connections. This gives (1/3, 2/3) for `hcb`, (1/2, 1/2) for `sql` and (1/2, 0) for `kgm`.
- `direction` is an angle in degrees from the first cell vector. Without it the direction with the least contact between
  the layers is taken; equal ones are ordered by a fixed rule and never by rounding errors. Contact is the sum of
  (radii / distance)^12 over all close pairs of atoms. The closest pair alone says too little: for layers that lie flat on
  each other it is the same in most directions. `direction` with a stacking that has no slip is an error.
- `spacing` is the distance from one layer to the next in angstrom, as papers report it. Without it, the distance of the
  given framework is kept.
- Several layers in one cell are taken apart if they are equal, evenly spaced and do not reach into each other. Results of
  earlier stackings are such frameworks, so stacking them again starts from the layer. All others are stacked as one unit.
- Layers that overlap cause a warning, which names a spacing that has room.
- Frameworks that are not layers are refused with the number of directions in which they repeat.

### Interpenetration

`interpenetrate(framework, copies=2, *, shift=None, inverted=False)` and
`max_interpenetration(framework, limit=20)`

- Without `shift`, all vectors that lead back to the lattice after `copies` steps are tried, and the one that leaves the
  most room between the copies is taken. This is the usual kind, in which all copies are related by one translation.
- The lattice is that of the net, not that of the atoms. Neighboring nodes of MOF-5 are mirror images, so its cell holds
  eight of them, and the second net is moved by (1/4, 1/4, 1/4) of that cell. Two steps lead to the next node, but not to
  the same atoms. Blocks can push the nodes aside, so translations are also looked for after every slot has moved to the
  middle of its neighbors. If `info` holds no net, half cell vectors are tried as well.
- `shift` is that vector in fractions of the cell, or one vector for each further copy.
- `inverted=True` turns every second copy into its inversion image and searches the position freely.
- "Room" is the smallest distance between atoms of different copies, divided by the sum of their van der Waals radii.
  Below the limit of `contacts.py` the copies overlap: this raises an error that names the largest number of copies that
  has room. With a `shift` given by the user it is a warning.
- `max_interpenetration` counts down from a bound, since three copies may collide where four do not. Where no translation
  leaves room, it tries an inverted copy, too. It returns the number, whether the copies have to be inverted, and the room.
  It is an upper limit of what has room: real materials often have fewer nets. The room tells tight ones apart: 0.95 and
  more in the crystals of COF-300 and COF-320, and 0.85 for a second net of HKUST-1, which has only one. No limit
  separates the two kinds, because nine rigid nets of COF-320 with ideal blocks are at 0.85 as well.
- Layers and rods are refused.

### What both record

`info["packing"]` holds what was asked for and what was chosen, including the room between the pieces. All other entries
of `info` describe the new structure: the net has the slots of all copies, so `net_identity.components` counts them.
Entries that cannot be carried over are left out rather than wrong. The net gets the space group P1, because the
symmetry of the packing is not worked out. `copy_of_atom` tells the layers or copies apart, `offsets` and `shifts` can be
passed in again to repeat a result, and CIF files repeat the `summary`.

## How we know that it works

Real structures decide. Each row compares cell, atom count, distance between layers or copies, and the net.

| Material | Expected |
| --- | --- |
| COF-5 | eclipsed or slightly slipped, 3.46 Å between layers |
| COF-1 | staggered, two layers in 6.7 Å |
| MOF-5, interpenetrated | two nets have room, three have not |
| IRMOF-9, IRMOF-11 or IRMOF-13 | two nets |
| COF-300 | five nets of `dia` |
| COF-320 | nine nets of `dia` |

A structure that cannot be reproduced is reported with its numbers, not left out.

Results. "Blocks" are drawn with usual bond lengths or taken from the database; "crystal" means one net cut out of the
published structure. Lengths are in angstrom, room is relative to the sum of the van der Waals radii.

| Material | Published | Ours |
| --- | --- | --- |
| COF-1, blocks | a 15.65, c 6.70, staggered | a 14.93, c 6.70, offset (1/3, 2/3), 84 atoms, room 0.94 |
| COF-5, blocks | a 29.70, c 6.92 for two layers | a 30.03, c 3.46 eclipsed (room 0.90) or 6.92 serrated (0.97) |
| MOF-5, blocks | a 25.82, one or two nets | a 25.93, two nets at (1/4, 1/4, 1/4), room 1.40; no room for three |
| IRMOF-10, blocks | a 34.40; IRMOF-9 has two nets | a 34.68, two nets, room 2.07; three have room (1.15), four not |
| COF-300, blocks | a 28.13, c 8.88, five nets | a 27.99, c 10.20, five nets along c, room 1.57; at most eight |
| COF-320, blocks | a 30.17, c 7.28, nine nets | a 34.15, c 6.92, nine nets, room 0.99; at most nine |
| COF-300, crystal | seven nets | all atoms within 0.01 of the crystal; at most eight |
| COF-320, crystal | nine nets | all atoms within 0.01 of the crystal; at most nine |
| Cd(CN)2, crystal | two nets | all atoms within 0.01 of the crystal; at most three |

The diamond nets of COF-300 and COF-320 are stretched along c or squeezed in the crystal. Rigid copies of an ideal net do
not show that, so their cells differ from the published ones while the number of nets agrees.

Further checks: bond lengths before and after are equal; the graph of every copy is isomorphic to the original; moving
the whole input, wrapping it or listing its atoms in another order changes nothing but the order; results are equal with
Accelerate and OpenBLAS.

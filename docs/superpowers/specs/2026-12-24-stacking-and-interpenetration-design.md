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
- Layers that interpenetrate each other, as in 2D to 2D parallel entanglement. They are refused with a reason.

## Decision

A new module `packing.py` with functions that take a finished `Framework` and return a new one. The input is not changed.

| Approach | Result |
| --- | --- |
| **Functions on finished frameworks (chosen)** | Works with both builders and with edited or relaxed structures. The builders stay as they are |
| Options of `Builder.build` | Both builders would need them, and every new packing would mean building again |
| Changing the net before the build | Exact for the nets that RCSR lists, such as `dia-c5`, and possible today. It cannot answer how many copies have room, because atoms are not known yet |

### Layers

`stack_layers(framework, stacking, *, slip=1.7, direction=None, spacing=None)`

`stacking` is a name or a sequence of offsets, one per layer, in fractions of the two repeating cell vectors.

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
  the layers is taken; equal ones are ordered by a fixed rule and never by rounding errors.
- `spacing` is the distance from one layer to the next in angstrom, as papers report it. Without it, the distance of the
  given framework is kept.
- A framework that already holds several layers per cell is stacked as one unit, unless its layers are equal.
- Frameworks that are not layers are refused with the number of directions in which they repeat.

### Interpenetration

`interpenetrate(framework, copies=2, *, shift=None, inverted=False)` and
`max_interpenetration(framework, limit=20)`

- Without `shift`, all vectors that lead back to the lattice after `copies` steps are tried, and the one that leaves the
  most room between the copies is taken. This is the usual kind, in which all copies are related by one translation.
- `shift` is that vector in fractions of the cell, or one vector for each further copy.
- `inverted=True` turns every second copy into its inversion image and searches the position freely.
- "Room" is the smallest distance between atoms of different copies, divided by the sum of their van der Waals radii.
  Below the limit of `contacts.py` the copies overlap: this raises an error that names the largest number of copies that
  has room. With a `shift` given by the user it is a warning.
- Layers and rods are refused.

### What both record

`info["packing"]` holds what was asked for and what was chosen, including the room between the pieces. All other entries
of `info` describe the new structure: the net has the slots of all copies, so `net_identity.components` counts them.
Entries that cannot be carried over are left out rather than wrong.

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

Further checks: bond lengths before and after are equal; the graph of every copy is isomorphic to the original; moving
the whole input, wrapping it or listing its atoms in another order changes nothing but the order; results are equal with
Accelerate and OpenBLAS.

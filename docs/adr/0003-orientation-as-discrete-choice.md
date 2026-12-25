# Choose orientations from a finite list on the relaxed net

| | |
| --- | --- |
| Number | 0003 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of 0.3](../superpowers/specs/2026-12-24-v0.3-design.md), decision 5; the study on the branch `origin/docs/edge-twist-research` |

## Context

Connection points do not decide everything. A linker has two of them, which fix its
axis but not its rotation about this axis. Some node blocks fit their slot in several
ways that are equally good. PORMAKE took whatever came first.

MOF-5 shows both problems. All its clusters pointed the same way, so the two
carboxylates of each linker were perpendicular. In the crystal, neighbouring clusters
are mirror images, and everything along a linker lies in one plane.

Two facts limit the solutions:

- The scaler moves nodes and cell freely. The scaled net has less symmetry than the
  net in the file, so rules that rely on the ideal symmetry do not fit it.
- For a common case, a benzene ring between carboxylates, the overlap of atoms hardly
  changes with the angle. An optimizer that looks only at overlap has nothing to
  follow.

## Decision

PORMAKE lists all orientations of every node block that fit equally well on the
scaled net, and chooses one combination for the net as a whole.

- **Angle.** Two flat groups that are bonded have a preferred angle. It weighs
  conjugation, which wants them in one plane, against contacts between their atoms.
  This gives 0 degrees for a carboxylate on a benzene ring and about 40 for two rings.
  A linker is turned to the angle that suits its two neighbours best, and turned further
  only when atoms would overlap.
- **Combination.** Two estimates rate a combination without building it: how well the
  angles fit, and how well the blocks close the edges of the net. Up to 5000
  combinations all are rated. Above, a heuristic looks for the best one.
- **Check.** Up to three combinations of each estimate are built, and the structure with
  the least strain is kept. Among those that differ by less than 2 %, the one whose nodes
  and cell fit best is taken (`SAME_STRAIN` in the
  [Handbook](../handbook/numerics.md#placing-nodes-and-scaling)). The estimates ignore
  atoms far from the joints, so the first combination is not always the best one.

## Trade-off

**For:** The result is the same in every run and needs no force field. MOF-5 on
`pcu * 2`, built from blocks that were cut from its crystal, agrees with this crystal
within 0.03 ångström for every atom. Different linkers on edges of the same type are no
special case.

**Against:** The energies are simple estimates with a few chosen weights, not a force
field. They cannot tell apart angles of nearly equal energy. The heuristic may miss the
best combination on large nets. MOF-5 needs a doubled cell, and the user has to ask
for it.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Rules from the ideal space group, as in the [fork by geonho42](https://github.com/geonho42/PORMAKE) | The scaled net no longer has this symmetry. The fork also uses a machine-learned force field to decide between angles, and does not support several edge types in one structure |
| Perturb the nodes slightly and relax them, as the roadmap proposed | The good orientations are separate points, not connected by a smooth path. Listing them is exact and does not depend on the size of a perturbation |
| Minimize the overlap of atoms for every linker | The overlap is nearly flat in the most common case |
| Optimize all angles together and pull equivalent edges towards the same angle | Edges that are equivalent in the ideal net need not be equivalent after scaling |
| Leave the rotation to the user and to a later force field calculation, as AuToGraFS does | This is the manual step that the project wants to remove |

## Consequences

- Builds with the same input as in 0.2.3 give another geometry with the same bonds.
  `optimize_orientation=False` leaves the orientation as arbitrary as it was.
- `info` reports how far the angles are from the preferred ones, so that a user can
  judge them.
- When a larger cell may allow a better arrangement, `info["better_supercell"]` and the
  log name it. This is an estimate: of 142 such hints, 99 led to a clearly better
  structure and 24 to a worse one. PORMAKE does not enlarge the cell by itself, because
  that changes the slot numbers. [Record 0009](0009-larger-cells-without-asking.md)
  replaces this point.

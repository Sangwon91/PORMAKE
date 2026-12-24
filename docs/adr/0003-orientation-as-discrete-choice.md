# Choose orientations from a finite list on the relaxed net

| | |
| --- | --- |
| Number | 0003 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of 0.3](../superpowers/specs/2026-12-24-v0.3-design.md), decision 5; the study on the branch `origin/docs/edge-twist-research`; commits `57e7fa0`, `2844da5`, `17e0249` |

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
scaled net, and chooses the combination that lets the flat groups at both ends of
each linker lie in one plane.

The rotation of a linker follows from its two neighbours by a formula. A scan of the
angle is used only when atoms would overlap. The new structure is kept only if nodes
and cell fit as well as before.

## Trade-off

**For:** The result is the same in every run and needs no energy model. MOF-5 on
`pcu * 2` agrees with the crystal within 0.03 ångström for every atom. Different
linkers on edges of the same type are no special case.

**Against:** Flat is not always the best geometry. Biphenyl, for example, is twisted
in reality. The search over combinations is a heuristic and may miss the best one on
large nets. MOF-5 needs a doubled cell, and the user has to ask for it.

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
  `optimize_orientation=False` gives the old placement.
- `info` reports the remaining angles, so that a user can judge them.
- When a cell is too small for the best arrangement, a warning names a supercell.

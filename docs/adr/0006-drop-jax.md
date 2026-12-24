# Replace JAX with a gradient written by hand

| | |
| --- | --- |
| Number | 0006 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | Commits `bad7cc1`, `2ff931a` |

## Context

The scaler minimizes a sum of squares and needs its gradient. JAX computed it
automatically. No other part of PORMAKE used JAX.

JAX is a large package. It compiled the function again for every new size of net,
which costs time when a script builds on many nets. It used single precision by
default. The README told Windows users to work in WSL because of it.

## Decision

The gradient of the scaler is written out in NumPy, and JAX is no longer a dependency.

The function that is minimized, and its minimum, stay the same.

## Trade-off

**For:** Installation is smaller. There is no compilation, and the calculation uses
double precision. A computer without support for JAX can run PORMAKE.

**Against:** Whoever changes the function has to change the gradient as well. A test
compares the gradient with finite differences and fails if this is forgotten.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Keep JAX | A large dependency, and a compilation for every new size of net, for a few lines of calculus |

## Consequences

- PORMAKE needs only NumPy, SciPy, ASE, pymatgen, spglib and networkx.
- Cell lengths can differ from those of 0.2.3 in the last digits, because the
  calculation is more precise.
- Nothing known excludes Windows any more, but it is not tested.

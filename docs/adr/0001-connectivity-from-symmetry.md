# Compute the edges of a net from its symmetry and prove them

| | |
| --- | --- |
| Number | 0001 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of 0.3](../superpowers/specs/2026-12-24-v0.3-design.md), decision 2; commits `447ee2f`, `89485a1`, `c8d144c` |

## Context

A net file lists one edge of each kind. The program has to find the others and
the two nodes that each edge joins. Until version 0.2.3, PORMAKE placed the
midpoints of the edges and then looked for the nodes nearest to each midpoint.

This went wrong when two edges had the same midpoint or when a node was close to
an edge that does not end there. 40 of the 2404 bundled nets did not load
([issue 27](https://github.com/Sangwon91/PORMAKE/issues/27)). Five others loaded
with wrong edges: `hjm`, `sxt`, `ulf`, `yyz` and `dng-a`. Nothing told the user.

RCSR adds a second problem. Its files give only midpoints, and for layers they give
no edges at all.

## Decision

PORMAKE expands every edge together with its two ends by the space group, and
accepts a net only if it reproduces the published coordination numbers and, where
the source has them, the coordination sequences.

An edge is identified by its two nodes and the lattice vector between them, never by
a position. Distances are used in one case only: to propose edges that the source
leaves out. The sequences then decide whether a proposal is right.

## Trade-off

**For:** All bundled nets load, and a test compares each of them with the numbers
that RCSR publishes. A misprint in a source is found instead of being built.

**Against:** The code is longer: `src/pormake/connectivity.py` has about 1000 lines.
The slowest net of RCSR, `fav`, takes about five seconds. Nets that contradict
themselves are refused, so nine records of RCSR cannot be used.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Keep the search by distance and tune its limits | No limit is right for all nets. In `scu-h`, two edges cross at their midpoints, and no distance tells them apart |
| Correct the failing files by hand | It repairs known errors only. The five wrong nets did not fail, and new nets of RCSR would bring new cases. Two files, `llw-z` and `mhq`, did need a correction, because their coordinates put different nodes in the same place |

## Consequences

- Slot numbers of the nets that loaded before stay the same. The order of the
  neighbours of a slot is now defined, and differs from the old one, which came from
  an unstable sort. Saved `permutations` of older versions do not apply any more.
- `src/pormake/topology.py` needs no search for neighbours.
- A new source of nets has to provide coordination numbers. If it also provides
  sequences, its nets are proved without more work.

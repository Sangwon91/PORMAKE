# Try larger cells where rods and sheets do not fit

| | |
| --- | --- |
| Number | 0015 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-27 |
| Decider | The owner of the project |
| Source | A measurement of all bundled rods on the nets and with the linkers of their crystals |

## Context

One cell of `sql` holds one rod, so all rods of the structure are turned in the same way. In
many crystals neighbours differ: every other row is turned over, or the rods alternate like the
squares of a chessboard. Of the 532 pairs of a bundled rod and a net of its crystals, each with the
first linker, `PeriodicBuilder` refused 104 and bent a bond by more than 10 degrees in 168. The
blocks and the net were those of a crystal, and nothing told the user what was missing.

[Record 0009](0009-larger-cells-without-asking.md) has `Builder` take larger cells. There, a model
of the joints tells in advance whether it is worth it. For rods there is no such model: whether
they fit is known only when they are joined.

## Decision

If rods or sheets do not fit in the cell of the net, or only with a bond that is bent by more
than 10 degrees or with atoms that overlap, `PeriodicBuilder` joins them on larger cells as well:
first on all cells of twice the size, then on the one that is doubled in both directions. Cells
that an operation of the net maps onto each other are tried once. A larger cell is taken if at most half of
the misfit per rod is left. `info["supercell"]` tells which it was, and `max_enlarged_atoms`
limits it, as for `Builder`.

## Trade-off

**For:** SBMOF-1 is built with bonds that are bent by 3 degrees and not by 25. Rods whose crystals
have two kinds of places are built and not refused.

**Against:** Where the blocks do suit neither, the answer takes several times as long. The
number of slots no longer follows from the net alone, and `build_all` can return structures of
different sizes.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Name the larger cell and leave the rest to the user | Record 0009 gives the reason: who needs it does not know that they do |
| Try larger cells always | What fits in one cell has no gaps and bends, so there is nothing to gain, and every build would take longer |
| Take a larger cell for any gain | The larger cell always has all that the smaller one has, so some small gain is common |
| Keep a cell for every rod in the index | It would help the pairs of rod and linker that a crystal has, but not a new linker |

## Consequences

- Nets that also have finite blocks on nodes, and those in three directions, keep their cell.
  There, all blocks are arranged together.
- `decompose` builds crystals again in their own cell.
- The page shows for each arrangement how many cells, atoms and slots it has.

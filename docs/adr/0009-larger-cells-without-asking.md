# Give a framework the cells that its blocks need

| | |
| --- | --- |
| Number | 0009 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-25 |
| Decider | The owner of the project |
| Source | A request of the owner: users cannot know which nets need this |

## Context

In MOF-5, neighbouring clusters are mirror images of each other. One cell of `pcu` has one
node, so every neighbour of a cluster is the cluster itself, and all rings are twisted by 90
degrees. [Record 0003](0003-orientation-as-discrete-choice.md) named the larger cell in
`info` and in the log, and left the rest to the user. Whoever did not read this got a wrong
MOF-5.

The name of the larger cell is an estimate. It comes from a model of the joints between
blocks, before anything settles. In 90 random structures, 8 larger cells were named. Of the
finished structures, 3 were clearly better, 3 were about as good and 2 were worse.

## Decision

Where a larger cell is named, `Builder.build` builds on it as well, up to
`max_enlarged_atoms`. It returns the larger structure if the strain per bond between blocks
falls clearly and no new overlap appears, else the smaller one. `info["supercell"]` tells
which it was.

## Trade-off

**For:** `pcu`, `N16` and `E14` give MOF-5 as in its crystal, in space group Fm-3m.

**Against:** The number of atoms and slots of the result no longer follows from the net
alone. Structures for which a larger cell is named take the time of both builds.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Take every larger cell that is named | One in four of them is worse |
| Double the cell of every small structure | It takes many times as long. In 25 structures without a named cell, 5 became better, and 6 worse |
| Try tripled cells as well | In 61 structures, the model of the joints never preferred one |
| Leave it as an option that is off | Those who need it do not know that they do |

## Consequences

- Blocks, permutations and defects that are given for a slot are repeated in every cell. The
  slots of the net keep their numbers.
- `decompose` builds crystals again in their own cell.
- With a custom scaler, which may only know the given net, and with open ends, for which there
  is no strain, the larger cell is named and not built.
- The page and the command have the same option.

# Sort the package by what it does, with the tests inside

| | |
| --- | --- |
| Number | 0010 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-25 |
| Decider | The owner of the project |
| Source | A request of the owner: vertical slices by feature, functional domain-driven design, tests in the slices |

## Context

The package had 52 modules side by side, with 29 500 lines. Only the decomposer and the web page
were folders. A table in the Handbook said which module may import which, and nothing
checked it. The tests were sorted by their size, so the tests of one feature were in several
places.

The dependencies were better than the layout: apart from `utils.py`, the modules fall into
groups that do not depend on each other in a circle.

## Decision

- **A folder for each thing that PORMAKE does:** `nets`, `blocks`, `database`, `assembly`,
  `rods_sheets`, `packing`, `decomposer`, `web`. Each has its tests in `tests/`.
- **`assembly` is sorted by stages, not by features.** Placing, turning and settling are one
  calculation, in which each stage works on the result of the one before.
- **Of functional domain-driven design, the parts that fit a calculation:** immutable values, pure
  functions, and files that are read and written at the edge.
- **What a folder may use is a list with reasons** in `tests/test_folders.py`. The test fails
  if a folder uses another one that is not listed, or a private name of it.
- **Old addresses stay.** `pormake.builder` and the others that version 0.2.3 had are the same
  modules as the new ones.

## Trade-off

**For:** What belongs to a feature is in one place, and a wrong dependency fails a test.

**Against:** The history of a file has to be followed over the move (`git log --follow`), and
branches that were started before it are hard to merge.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Leave the modules side by side | The table of dependencies in the Handbook was only a promise |
| Slices inside of `assembly` as well, such as one for linkers and one for nodes | Both take part in every stage. The code of a stage would be in two places |
| Aggregates, repositories and events | They manage state that changes over time. Here, a function gets a net and blocks and returns a structure |
| Name the folder `build` | Git and pytest skip folders with this name |
| Move the old addresses out with a warning | Scripts for 0.2 are attached to publications and should go on working |

## Consequences

- The wheel leaves out the folders called `tests`.
- What several folders use and none owns stays at the top: `cif.py`, `contacts.py`,
  `neighbor_list.py`, `local_structure.py`, `metals.py`, `log.py`, `bounded.py`, `time_limit.py`.
  These modules may not import a folder. [Record 0014](0014-nothing-loose-at-the-top.md)
  replaces this point.
- `utils.py` has become a list of old addresses. Record 0014 replaces this point as well: the old
  addresses are no longer files at the top.

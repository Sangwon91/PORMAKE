# Give each document one question, and each fact one owner

| | |
| --- | --- |
| Number | 0016 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-27 |
| Decider | The owner of the project |
| Source | The owner chose the six questions, the length of the README and where the examples go on 2026-12-27 |

## Context

Version 0.2.3 exported 6 names and had a README of 1,956 words. Before this decision, `pormake`
exported 38 names and the README had 10,300 words and 16 examples. Each function had been
described well where it was added, but nobody could say any more where all of them were, not even
the owner. Above all, no text said why they were there. The first version had been easy to like
because its idea fits in one sentence, and that sentence was hard to find now.

At the same time the number of texts was growing: README, Handbook, a skill for agents,
docstrings, and texts outside of this repository. The same facts were about to be written in all
of them.

## Decision

- **Every explanation starts with why.** The idea is still "choose a net and a few building
  blocks, and get the crystal". Six questions say where this did not hold for somebody, and each
  function answers one of them. `docs/handbook/purpose.md` owns their words and their order.
- **Each document answers one question of one reader.** `docs/handbook/documents.md` lists them.
- **Each fact has one owner.** Other places link to it, are made from it, or are tested against it.
- **`docs/features.md` lists every public function under its question,** and where it is explained.
  `tests/test_features.py` fails if one is missing there or no longer exists.
- **The README has one picture, one structure and links,** in fewer than 200 lines. Its examples
  moved to `docs/examples.md`.

## Trade-off

**For:** A reader finds out within a minute what PORMAKE is for. Whoever adds a function has to
say why, before anything else. A missing line fails a test and is not found by a user.

**Against:** Links from other pages to an example in the README lead only to its top now. A
person who reads only the README sees one kind of framework. Six questions are more than one can
keep in mind at once.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Three groups: right, possible, easy | Easier to remember, but taking crystals apart and choosing a net would both be "easy", which says nothing |
| Keep the README complete | One page for every reader is too long for each of them |
| Leave four examples in the README | They would be there twice, and the second copy grows old |
| Write the list of functions by hand and trust reviews | The README explained `pormake.decomposer.Library`, which was not among the names that are promised to stay. No review noticed it, and writing this list did |
| Make all texts from one source | Their depth differs so much that hardly a sentence would be shared |

## Consequences

- `Library` is now among the names that `pormake` offers.
- The examples in Python can be deleted from `docs/examples.md` when a site for users has all of
  them. Until then they need a home here. The parts on the numbers of a build, the command line, the
  web page of `pormake web` and the installation stay, because they describe what runs on the
  computer of the user.
- Numbers in the README and in `docs/features.md` are few, so that few can grow old.

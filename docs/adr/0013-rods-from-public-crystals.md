# Bundle rods and sheets that a program cut from public crystals

| | |
| --- | --- |
| Number | 0013 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-26 |
| Decider | The owner of the project |
| Source | A request of the owner: many different rods and sheets of public crystals, with name, metals, net and source |

## Context

PORMAKE had six rods and sheets and three linkers for them, each cut by hand. About three of ten
crystals in CoRE MOF 2019 contain a rod or a sheet, with hundreds of different ones. Whoever wanted
another one needed the crystal and `cut_blocks` or `decompose`.

Since [ADR 0012](0012-net-of-blocks.md), `verify` can build nearly all of these crystals again from
their blocks. So a program can tell which of its own blocks are right.

## Decision

**All rods and sheets of CoRE MOF 2019 that pass the proof come with PORMAKE.** The decomposer cuts them,
and a block is taken only from a crystal that `verify` has built again with no atom except hydrogen farther
than 0.5 Å from its place. A linker that is turned about its axis does not count, because
neither blocks nor net say how it is turned. Left out are blocks of more than 300 atoms, and those
whose atoms only linkers hold together, such as a row of metal atoms.

- **Blocks are equal** if all atoms agree within 1 Å after one is laid on the other, as in every
  `Library`, also those that come with PORMAKE already. The one from the first crystal in the order of
  the names stands for all.
- **Names** are `R<number>` for rods and `S<number>` for sheets, those of the most crystals first.
  A name never changes and is never used again. New blocks get the next numbers, whatever their
  number of crystals. The nine blocks that were there keep their names.
- **An index** has one line for each block: atoms, connection points, periods, nets, linkers, the number of
  crystals, refcode, DOI and what is known about hydrogen. `find_periodic_blocks`, the command line, the page and the decomposer read
  it instead of the files.
- **Wrong atoms** are looked for in each block by itself, because a crystal with a mistake gives blocks
  with the same mistake, and passes the proof. The rules and what they miss are in
  [Data sources](../handbook/data-sources.md#atoms-that-cannot-be).
- **The source** is in every file, as the license of CoRE MOF 2019 (CC BY 4.0) asks.

`.github/scripts/add_periodic_blocks.py` does this with the libraries of
`pormake.decomposer.Library`. Several can be filled at the same time.

## Trade-off

**For:** Rods and sheets can be found like nodes and linkers, and each has a crystal that proves it.
The decomposer names the rods that it finds.

**Against:** The wheel grows from 2.7 to 5.7 MB. The package is not under MIT alone any more: its
license is `MIT AND CC-BY-4.0`. The second part concerns only the files of these blocks, and
asks whoever passes them on to name the source. Nobody has looked at every block. CoRE MOF 2019 had
its solvent removed, also where it was bonded to metal atoms, so some metal atoms lack a water molecule that
the real material has. Some blocks differ only in how a flexible part lies.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Choose some dozens by hand | Who needs a rod needs the one with this metal and this number of connection points. Nobody can guess which |
| Let users make a library of their own from CoRE MOF 2019 | It takes hours, and everybody would get other names |
| Download them on demand, like nets of RCSR | They are small, and a file that never changes needs no server |
| One file for all blocks | Nobody could open a single one in a viewer, and every change would touch the file |
| Take blocks without the proof as well | A block that does not give back its own crystal cannot be trusted for another one |

## Consequences

- `periodic_block_names()` has many more names, so a loop that loads all blocks takes seconds.
- `known_as` of rods and sheets in crystals now often has a name where it was empty.
- Blocks from other sources can be added with the same script, if their license allows it.

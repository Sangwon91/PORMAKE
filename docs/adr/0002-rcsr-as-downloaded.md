# Download the RCSR files as they are and keep them

| | |
| --- | --- |
| Number | 0002 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of 0.3](../superpowers/specs/2026-12-24-v0.3-design.md), decision 4; commits `d647ac1`, `513b3bf` |

## Context

PORMAKE contains 2404 nets that were copied from RCSR years ago. RCSR lists more than
1300 others today, and layers such as `hcb`, which covalent organic frameworks need,
were never included
([issue 29](https://github.com/Sangwon91/PORMAKE/issues/29)).

RCSR publishes three text files with everything in them. There is no address for one
net. The files are small: the largest has 4.5 MB.

## Decision

When a name is not bundled, PORMAKE downloads the original RCSR file that may
contain it, keeps the file unchanged in a cache directory of the user, and reads the
net from there.

The cached file is used until the user asks for an update. The bundled nets stay and
are looked at first.

## Trade-off

**For:** Every net of RCSR is available by name. The file in the cache is the
original, so a better reader improves the result without a new download. Results do
not change while a study is running.

**Against:** The first use of such a net needs the network. Two people can have
files of different dates. RCSR has misprints, so PORMAKE has to carry a list of
corrections. The second server has no HTTPS, so data from there is not protected against
changes on the way; PORMAKE warns when it had to use it.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Import all nets into the package again | The copy grows old in the same way as the last one, which now misses more than 1300 nets |
| Download one net at a time | RCSR has no address for a single net |
| Keep converted nets instead of the original text, as the pickle files of 0.2.3 did | Old pickles were loaded without a notice after the net file had changed. Reading the text is fast enough |

## Consequences

- One module, `src/pormake/rcsr.py`, owns the network. The tests run without it.
- `PORMAKE_CACHE_DIR` and `PORMAKE_OFFLINE` control the cache and the network. A
  cluster without internet can use a cache directory that was filled elsewhere.
- A bundled net keeps its slot numbers even if RCSR changes its record.
- A weekly job checks that the files can still be fetched and read.

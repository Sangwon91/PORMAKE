# Fix the fifth sample before measuring it

| | |
| --- | --- |
| Number | 0017 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-30 |
| Decider | The owner of the project |
| Source | The owner asked for one more COF search and then a measurement using the available eligible structures |

## Context

The third and fourth samples failed the zero-defect limit. Both remain in the
[sample history](../../tests/data/samples/README.md). All 984 earlier COF files
have already served in a sample or in development. A new seed cannot make them
unseen. Public collections can contain multiple calculations for the same
synthesized product. Counting all these models would exaggerate the evidence.

## Decision

For the fifth assessment of 1.0.0, include every eligible COF the independent
search can substantiate, up to 250. Fix the count and the digests of the lists
before measuring any result. A partial run cannot qualify. Keep 950 previously
unused MOFs, the 1,000 development MOFs and every performance and defect limit.

Apply the exception only to the paired results of this sample on one commit.
The original limits continue to apply to earlier assessments and other releases.
If the assessment fails, retire this sample as well. A future change requires
a new decision before any new measurement.

## Trade-off

A smaller COF sample gives a less precise estimate of COF performance. Report
the separate denominators, uncertainty and limitations of the experimental
evidence. In particular, the original confidence statement for 1,200 independent
crystals cannot be transferred to a smaller sample or to related compounds
reported together.

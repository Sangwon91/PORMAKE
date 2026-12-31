# Use new experimental structures for the sixth assessment

| | |
| --- | --- |
| Number | 0018 |
| Status | Accepted in [PR 227](https://github.com/Sangwon91/PORMAKE/pull/227). The [single assessment](../handbook/stable.md#the-sixth-sample) is complete |
| Decision date | 2026-12-31 |
| Decider | The project owner |
| Source | The owner requested a new assessment with independent experimental data and all eligible COFs available after a further search |

## Context

The [fifth measurement](../../tests/data/samples/README.md#the-fifth-sample)
found three serious defects and an adjusted MOF accuracy gap of 12.26
percentage points. It included 385 layers among 950 unknown MOFs. The
development set contained only three layers in 1,000. Adjustment for the
kind of building block cannot remove every difference in connectivity or
crystal preparation. The earlier assessment remains a failure.

## Decision

Use original diffraction records from the Crystallography Open Database
for 950 previously unused MOFs. Match the development distribution first
on connectivity, then on size and metal composition. Retain the same
1,000 development files. Publish the achieved balance and keep the
original calculation of the accuracy gap. Report the raw difference and
the results by connectivity as well.

Use all newly eligible COF models from the independent search, up to 250.
The [Handbook](../handbook/stable.md#the-sixth-sample) fixes the counts
and manifest digests before any measurement. Compare all unknowns on
the same commit after limits 3–8 pass. Zero serious defects and a gap
of at most five percentage points are still required. Include every
refusal in the denominator.

Only the paired results of this one assessment of 1.0.0 may use its COF
count. Keep the fifth sample closed and its reports readable. Retire
the sixth sample after use. Any later assessment needs a separate decision.

## Limits of the evidence

Ordered deposits with complete chemical formulas can differ from the
solvent-cleaned development files. The selection favors structures with
clear organic bridges. Related COFs in one paper can share modeling
assumptions. Report the evidence for their coordinates, the uncertainty
at the observed counts and a comparison giving each paper equal weight.
The confidence statement for 1,200 independent crystals does not carry
over to this sample.

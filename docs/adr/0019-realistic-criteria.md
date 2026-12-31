# Separate new crystals from regression checks

| | |
| --- | --- |
| Number | 0019 |
| Status | Accepted |
| Decision date | 2026-12-31 |
| Decider | The project owner |
| Source | The owner asked for practical criteria for everyday use and release of 1.0.0 once they are met |

## Context

The owner relaxed the criteria **after** the [sixth assessment](../../tests/data/samples/README.md#sixth-assessment-results)
failed. That assessment remains a failure under [decision 0018](0018-sixth-sample.md).
Six MOFs had serious defects where zero were allowed. The adjusted accuracy
loss was 7.53 percentage points where five were allowed. Four of the six
defects came from the checker. They still count.

Even at a true defect rate of one in 950, the probability of observing
none in 950 independent MOFs is only (949/950)⁹⁵⁰, about 37 %. Each
attempt used up another 950 MOFs. The comparison with development also
measured the mix of crystals. Layers accounted for 38 % of the sixth
MOF sample and 0.3 % of development. Adjusting for rods and sheets did
not remove this difference.

## Decision

Supersede the zero-defect rule and the comparison between different
samples for future assessments. Keep the original records and retirement
of the sixth sample. Freeze a new commit and use the [seventh draw](../../tests/data/samples/README.md#the-seventh-sample)
for the first application of the [new limits](../handbook/stable.md#the-limits).

Allow an observed serious defect rate of up to 1 % on new crystals.
For context, the [MOSAEC preprint](https://chemrxiv.org/engage/chemrxiv/article-details/6706b96312ff75c3a1fb0365)
reports structural errors above 40 % in most of 14 MOF databases.
Input errors and software failures measure different things. The owner
chose 1 % as a practical tolerance. Keep counting failures of the checker,
timeouts and memory overruns. Report the uncertainty separately.

Use the same known crystals each time to detect regressions. Compare
MOFs, COFs and the development set separately so gains in one group
cannot hide a loss in another. Minor releases repeat this check because
new samples are scarce. Add an absolute build time limit because a
relative comparison alone could permit a slow build.

Two clean tester rounds in succession required starting over after each
correction. Accept one independently reviewed round with at most three
serious findings, all corrected, and replay the scripts on the present
commit. Keep deliberate changes to the code as a periodic check on test
quality. Only the GitHub jobs and line coverage decide limit 6.

## Consequences

A pass permits some observed failures. It cannot establish that the true
defect rate is below 1 %, or that the same rate holds for disordered
structures or COFs. A failed seventh draw becomes known evidence only.
Another attempt at 1.0.0 then requires independent crystals and a new
commit. No result from the sixth assessment qualifies the release.

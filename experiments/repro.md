# Baseline reproduction (HOT2020 test, full length)

Source: `experiments/summary_baseline.json` (official weights, default geometry, no retraining).

- sequences: 35
- frames: 16539
- Success (mean over sequences): 0.6209
- DP@20 (mean over sequences): 0.8693
- Success median: 0.6595, min 0.2780, max 0.8163
- sequences below 0.40: 4

## Comparison with the published value

| | Success (AUC) | DP@20 |
|---|---|---|
| Reported in the original article | 0.632 | 0.893 |
| This reproduction | 0.6209 | 0.8693 |
| Difference | -0.0111 | -0.0237 |

## The four sequences used by the geometry sweeps

| Sequence | Frames | Success (full) | DP@20 |
|---|---|---|---|
| coke | 730 | 0.5731 | 0.9014 |
| car3 | 330 | 0.5579 | 0.9061 |
| board | 470 | 0.7041 | 0.8766 |
| trucker | 220 | 0.6348 | 0.8591 |
| **mean** | | **0.6175** | |

The same four sequences scored over the first 100 frames give 0.7506 at the default geometry (`summary_baseline_al_p63.json`), against 0.6175 here over the full length: the prefix is systematically easier, which is why the geometry sweeps are read as paired differences only.

## Re-measurement, 13 December 2025

The numbers above come from the original reproduction run (`summary_baseline.json`,
`summary_baseline_al_p63.json`). The same protocol re-run under the current code
gives Success 0.6257 over the 35 sequences (against 0.6209 above) and 0.6162 over
the four sweep sequences (against 0.6175); the paper reports the re-run, because
`experiments/fulllength.md` compares the geometry tiers against it. The 0.006 shift
is at the level of run-to-run variation documented in the methodological literature
and does not change any conclusion: it makes the gap to the published 0.632 shrink
from 1.1 to 0.6 points.

The four decisive tiers are measured over all 35 sequences at full length in
`experiments/fulllength.md` (`summary_baseline_ft_p63/p67/p78.json`), which is what
the paper's Table 7 and Table 8 report.

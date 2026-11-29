# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A Python 3.13 (standard library only) solver that reads one vibration
series per `.in` file and classifies its baseline trend as
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, estimating the onset time of any confirmed change.

## How it works

All work is done in log10 amplitude space with medians throughout, so
heavy tails and uneven sampling stay harmless:

1. **Floor / inactive detection.** The largest log-gap (≥ 0.30) that
   separates a tight low cluster whose median sits ≥ 5× below the rest
   marks inactive floor readings; an Otsu split is accepted only when
   the classes are well separated, the low class is tight, and a real
   gap exists — so a genuine 2× step is never mistaken for a floor.
   Contiguous low runs (≥ 3 readings or ≥ 3 days) are inactive;
   isolated low readings during active periods count as active
   timestamps (glitches) but their values are ignored.
2. **Glitch removal.** Single readings far from both neighbouring
   medians are dropped from values, kept as timestamps.
3. **Rules A / B.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
4. **Change scan.** For each split, the median of the previous 20
   readings versus the median of the next 5; the largest upward jump
   is the candidate. The scan runs to the tail so a rule-C departure
   (2–5 elevated tail readings within 7 days) is seen, and tail
   candidates need a clearly larger jump. Confirmation needs ≥ 6
   pre-onset readings spanning ≥ 10 days and ≥ 7 post-onset readings
   spanning ≥ 14 days, checked around the estimated onset; the
   ambiguous band (6 post readings, or post span 7–14 days) gives
   `insufficient_data`.
5. **Shape.** End level still high and rising from the onset →
   `sustained_rise`; high and flat → `step_stable`; a multi-reading,
   multi-day peak that recovers toward baseline → `spike_recovery`;
   a return to the earliest regime, or a brief transient, →
   `no_change`.
6. **Onset.** For a gradual rise, a line fitted to the early-rise band
   (10–40% of the way from baseline to peak, raw values) is
   extrapolated back to the baseline; otherwise the onset is found by
   walking back from the candidate while the 5-point smoothed median
   stays above the baseline plus a noise-aware margin.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out python3 main.py
# writes out/<id>.out, one JSON line: {"label": ..., "onset_time": ...}
```

## Dev results

8/8 public examples pass the reference checker (~80 ms per case,
well under the 1200 ms cap; a synthetic 30,000-point case runs in
~600 ms):

| case | label | onset |
| --- | --- | --- |
| dev-1 | sustained_rise | 43.50 (ref 42.09) |
| dev-2 | no_change | — |
| dev-3 | insufficient_data | — |
| dev-4 | step_stable | 73.90 (ref 74.09) |
| dev-5 | no_change | — |
| dev-6 | step_stable | 50.70 (ref 50.99) |
| dev-7 | spike_recovery | 38.99 (ref 38.99) |
| dev-8 | no_change | — |

## License

MIT — see [LICENSE](LICENSE).

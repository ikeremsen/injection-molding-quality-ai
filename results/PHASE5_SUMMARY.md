# Phase 5 summary: suggesting better settings on Dataset 3 (León)

Scripts: `scripts/phase5_leon_surrogates.py` (≈1 min), `scripts/phase5_leon_optimise.py` (≈5 min),
`scripts/phase5_report.py`. Shared code: `src/imqai/leon.py`. Tables: `results/tables/phase5_*.csv`.
Figures: `phase5_surrogates.png`, `phase5_tradeoffs.png`, `phase5_hypervolume.png`.

## Question
Can models trained on the 1000 tested setting combinations of Dataset 3 (León) point to settings that hit the target
part weight (5.645 g) with low energy and a short cycle, without producing short shots? Every suggestion below is a
**hypothesis to test on the machine**, not a proven improvement.

## Setup
- **Targets** (the paper's definitions, so results stay comparable): part weight = mean of the 5 weighed parts;
  weight variability = max |part − batch median|; energy per batch (dataset scale, ~40 Wh); good part = label G
  (part produced without heavy short shots); cycle time = 15.66 + injection time + holding time (exact in the data,
  no model needed).
- **Cleaning:** one energy value of 268 Wh (batch 403, median 43 Wh) treated as a recording error. Twelve batches
  contain one part more than 0.5 g away from the batch median (likely typos); kept, to stay with the paper's
  definitions. Weight, variability and energy are learned only from batches that produced parts (G or Y).
- **Candidate models:** constant guess (baseline), quadratic response surface (classic DoE model), random forest,
  gradient boosting. The best model per target is chosen by a fixed rule (lowest cross-validated MAE / highest AUC).
- **Validation:** random 5-fold CV × 3 seeds (every row is a different setting combination), plus a harder test:
  train on the 768 full-factorial grid points, test on the 232 space-filling points that lie between the grid levels.
  External check: the 7 settings the paper re-ran on the machine.
- **Search:** NSGA-II (pymoo), 100 × 200 = 20 000 model evaluations, 5 seeds, versus random search with the same
  budget, versus simply picking the best of the 1000 already-tested settings. Objectives: predicted energy,
  |predicted weight − 5.645 g|, cycle time. Constraint: predicted P(good part) ≥ 0.9. Settings stay inside the tested
  ranges and are rounded to the machine's resolution.

## 1. How far the models can be trusted

| Target | Chosen model | Random 5-fold CV | Grid → in-between points | Constant guess (CV) |
|---|---|---|---|---|
| Part weight | random forest | MAE **0.041 g**, R² 0.94 | MAE 0.116 g, R² 0.48 | MAE 0.220 g |
| Good part (G) | random forest | AUC **0.995**, balanced acc. 0.97 | AUC 0.92, balanced acc. 0.78 | AUC 0.50 |
| Energy per batch | gradient boosting | MAE 5.4 Wh, R² **0.08** | MAE 6.9 Wh, R² 0.10 | MAE 6.2 Wh |
| Weight variability | gradient boosting | MAE 0.040 g, R² **≈ 0**; pass/fail vs 0.073 g at chance (0.51) | worse | MAE 0.040 g |

- **Part weight** is predicted well — the random-forest CV error (0.041 g) matches the paper's best (0.038 g). The
  harder test is much worse: the grid only has holding pressures of 5, 20 and 35 bar, and the target weight sits
  between 5 and 20 bar, so suggestions there rely on the 232 in-between points.
- **On the paper's 7 machine-tested settings** the weight model is off by 0.022 g on average (measured 5.569–5.691 g).
- **Good part vs short shot / no part** is predicted very well. Injection pressure dominates: below ~12.5 bar almost
  no batch produced a part (98 % "R").
- **Energy is barely predictable from the settings** (8–10 % of its variation). Melt temperature has a visible effect
  (median 38.9 Wh at 180 °C → 46.5 Wh at 240 °C), but in the grid it cannot be separated from run order (the grid
  was run in melt-temperature order), and neighbouring batches differ by 4.6 Wh on average (spread 8.3 Wh). On the
  paper's 7 points our energy predictions hardly change (32.3–32.9 Wh) and do not rank them like the paper's
  measurements (rank correlation −0.32). The paper reports energy MAPE ≈ 14 % but no baseline; here a constant guess
  is only 15 %.
- **Weight variability cannot be predicted from the settings** — no model does meaningfully better than a constant
  guess (MAE 0.0396 vs 0.0402 g), and its pass/fail call against the limit is at chance. The paper
  uses its prediction as a hard constraint (≤ 0.073 g); in its own machine check 3 of 7 suggested settings exceeded
  the limit, which fits this result. I therefore did **not** use variability as a constraint.

## 2. Search results

| Method (all judged by the same models) | Hypervolume (higher = better trade-offs) |
|---|---|
| NSGA-II, 20 000 evaluations, 5 seeds | **0.724 ± 0.001** |
| Random search, 20 000 evaluations, 5 seeds | 0.700 ± 0.005 |
| Best of the 1000 already-tested settings | 0.682 |

- NSGA-II beats random search consistently and reaches its level after ~2000 evaluations (figure
  `phase5_hypervolume.png`). The gain over the already-tested settings is real but modest.
- The measured best batches are not a fair comparison (their energy column contains implausibly low readings of
  9–17 Wh); they are listed in `phase5_measured_front.csv` for reference.
- **Energy hardly varies along the trade-off front** (predicted 30.4–33.6 Wh) — less than the energy model's error
  (MAE 5.4 Wh). On this data, energy cannot really be traded off; the energy objective mostly says "keep the melt
  temperature low".

## 3. Suggested settings (hypotheses)

All four lie in the same region: melt temperature 187–190 °C, injection pressure 22–24 bar, back pressure 22–23 bar,
short holding time. Predicted values are model outputs; "spread" is the disagreement between the random forest's
trees, a rough uncertainty.

| Suggestion | Melt T [°C] | Inj. time [s] | Inj. p [bar] | Hold p [bar] | Back p [bar] | Hold time [s] | Pred. weight [g] | Spread [g] | Pred. energy [Wh] | Cycle [s] | P(good) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| closest to target weight | 187 | 1.1 | 23 | 16 | 23 | 4.5 | 5.645 | 0.10 | 32.5 | 21.26 | 0.98 |
| lowest energy (weight within 0.02 g) | 190 | 1.1 | 23 | 16 | 22 | 5.6 | 5.641 | 0.09 | 31.1 | 22.36 | 0.98 |
| shortest cycle (weight within 0.02 g) | 190 | 0.5 | 24 | 8 | 22 | 4.0 | 5.639 | 0.17 | 32.9 | 20.16 | 0.94 |
| balanced (weight within 0.02 g) | 189 | 0.5 | 22 | 8 | 22 | 4.0 | 5.641 | 0.17 | 32.9 | 20.16 | 0.94 |

- **Consistent with the paper:** the "shortest cycle" and "balanced" suggestions are almost identical to the paper's
  "cycle time" point (189 °C / 0.5 s / 23 bar / 9 bar / 22 bar / 4.0 s), which measured **5.636 g** on the machine
  (our model predicts 5.637 g there). This is consistency, not independent proof: both analyses use the same data.
- **The weight precision is not real:** "within 0.02 g" is a model statement; the tree spread at these points is
  0.09–0.17 g, and the nearest tested batches weighed 5.71–5.84 g. The model points to a promising **region**, not
  an exact setting.
- **Practical next step:** a small confirmation run on the machine — e.g. holding pressure 7–16 bar and injection
  time 0.5–1.1 s around 189 °C / 23 bar / 22 bar — weighing every part.

## What Phase 5 adds
1. **Goal 3 has a first answer:** the models agree with the paper on the promising region, and NSGA-II finds slightly
   better trade-offs than random search or the already-tested settings.
2. **Only weight and "good part" are worth optimising on this data.** Energy is mostly noise relative to the settings,
   and weight variability is not predictable at all — a constraint on it would be cosmetic.
3. **For my own data collection:** to optimise energy, energy has to be measured per cycle with a known method (the
   per-batch values here are noisy and on a different scale than in the paper); to control part-to-part variation,
   the logger needs signals beyond the six settings (Phase 4: screw position, melt pressure, clamp force).

## Limits
- One small machine, one PP part, one material batch; nothing here transfers to another mold.
- "Good part" covers only weight and short shots, not warpage or appearance.
- Suggestions are only trustworthy inside the tested ranges, and are hypotheses until run on the machine.
- The energy column's scale and its relation to the paper's ~6 Wh values are not explained in the dataset
  description I had.

# Injection Molding Quality AI — a student research prototype

**Which machine signals and part data must be recorded on an injection molding machine to flag bad parts and choose
better settings? This repository answers that question with three public datasets as evidence.**

## Summary for reviewers

- **Problem:** the minimum data a logger on an injection molding machine must record to flag bad parts and improve settings.
- **Data:** Main dataset (SKZ): 564 parts, 47 setting points, 200 Hz curves + cavity pressure · Dataset 2 (Polenta):
  1451 production lenses · Dataset 3 (León): 1000 setting combinations, used for setting optimisation.
- **Method:** grouped cross-validation by setting point + leave-one-day-out; thresholds tuned on training folds only;
  day-proxy signals removed ([leakage](docs/GLOSSARY.md#leakage-cheating)); [label-shuffling check](docs/GLOSSARY.md#shuffling-check);
  [pVT](docs/GLOSSARY.md#pvt-model) physics baseline for part weight; nested forward selection of signal channels;
  NSGA-II on validated surrogate models, compared with random search and with the already-tested settings.
- **Key results:** bad-part [AUC](docs/GLOSSARY.md#auc) 0.96 on unseen setting points; waste vs acceptable lens AUC 0.93;
  part weight ±0.5 g, and across days the pVT baseline (r = 0.98) beat the ML models; rankings transfer to a new day,
  thresholds do not → recalibration needed. Minimum logger: screw position, melt pressure, clamp force, temperatures, setpoints.
  Settings (León): NSGA-II beats random search (hypervolume 0.724 vs 0.700) and points to the same region as the
  paper's machine-tested settings; energy and weight variability are barely or not predictable from the settings.
- **Main limitation:** SKZ labels describe whole setting points, not single parts — bad *settings* are recognisable;
  catching single bad parts in stable production is untested.
- **My role:** defined the research question, the datasets and the validation rules (grouped splits by setting point,
  leave-one-day-out, training-only thresholds, baselines, label-shuffling check); made the analysis decisions at each
  review step (using the published plan's values for the recorded setpoint errors, removing day proxies, removing the
  suspicious Polenta rows); Claude wrote and ran the code and drafted the write-ups.

---

## What a logger must record

This is the main result. Evidence: the results below and [the full signal table](results/tables/phase4_logger_signal_list.csv).

| Priority | Signal | How to record it |
|---|---|---|
| **Must** | screw position · melt pressure · clamp force | curves at ≥ 100 Hz, plus per-cycle values (cushion, screw stroke, peak pressure, holding-pressure level) |
| **Must** | mold temperature + coolant supply and return temperature for each mold half | one value per cycle |
| **Must** | all machine setpoints, and every change with a time stamp | from the controller ([OPC-UA / EUROMAP 77](docs/GLOSSARY.md#euromap-63-and-77)) |
| Should | injection speed · screw rotation and torque during dosing | curves |
| Optional | one cavity pressure sensor in the mold | only for molds where short shots are the main risk |
| Not needed | temperature-control unit pump and flow values · shop floor air temperature and humidity | — |

**Five practical rules — more important than any sensor:**

- **Label every part, not every setting point**, and weigh every part.
- **Link each part to its machine cycle** reliably (numbered tray slots, a counter, or a code on the part).
- **Record normal, stable production**, not only planned test runs — that is where single bad parts happen.
- **Log every cycle**, including warm-up after a setting change, with time stamp, material lot and mold ID.
- **Inspect a few reference parts every day** (weight and visual check) to recalibrate the model.

Plan for collecting and labelling my own data: **[docs/DATA_COLLECTION_PLAN.md](docs/DATA_COLLECTION_PLAN.md)**.

---

## How the pieces fit together

```mermaid
flowchart LR
    A["Molding machine<br/>pressures, screw position,<br/>temperatures, times"] --> B["Data logger<br/>one record per cycle"]
    B --> C["Model<br/>(machine learning)"]
    C --> D["Goal 1 · Predict quality<br/>OK or bad part, part weight"]
    C --> E["Goal 2 · Find the signals that matter<br/>= what the logger must record"]
    C --> F["Goal 3 · Suggest better settings<br/>(hypotheses to test on the machine)"]
    style D stroke:#2a78d6,stroke-width:3px
    style E stroke:#2a78d6,stroke-width:3px
    style F stroke:#8a8984,stroke-width:3px
```

Phase 1 = data audit · Goal 1 = Phases 2–3 · Goal 2 = Phase 4 · Goal 3 = Phase 5 · Phase 6 = final report.
All three goals have a first answer from public data; it still has to be checked on shop-floor data.

---

## The three datasets

Code and file names call them `skz`, `polenta` and `leon`.

- **Main dataset (SKZ).** Produced by SKZ – Das Kunststoff-Zentrum (German Plastics Center) with Fraunhofer IPA in the
  open ProBayes project. A KraussMaffei 160-750PX made one test part (a "warpage shell") on three days: 7 Dec 2021 with
  PP, 15 Dec 2021 with recycled ABS, 17 Mar 2022 with PP. It has the richest signals: machine curves at 200 Hz, a
  cavity pressure sensor, temperature-control data, a visual inspection of every part and its weight.
- **Dataset 2 (Polenta).** Published by Polenta et al. (2022) with production data from a lens maker
  (iGuzzini Illuminazione, Italy): road-lighting lenses from an Engel E-MAC 310/100 on 5 production days, 13 per-cycle
  values from the factory's MES, and 4 quality classes from a light-uniformity measurement. The only dataset from real
  production.
- **Dataset 3 (León).** Published by Pérez-González et al. (2026), University of León (Spain): a Mateu & Solé
  Minimat 60 made PP discs at 1000 setting combinations, with part weight, energy and cycle time. The best dataset
  for learning how settings change the part.

| Dataset | Size | Used for |
|---|---|---|
| Main dataset (SKZ) | 564 parts from 47 setting points (17 + 17 + 13 on the three days) | Goals 1 and 2 |
| Dataset 2 (Polenta) | 1451 lenses | Goal 1: check on production data |
| Dataset 3 (León) | 1000 setting points ("batches"), 5 weighed parts each | Goal 3: suggesting better settings |

**Terms used below.** A **setting point** is one combination of machine settings, i.e. one experiment; in the Main
dataset (SKZ) about 12 parts were made in a row at each (45 of 47 have exactly 12). The settings varied were cylinder
temperature, mold temperature, injection speed, holding pressure, cooling time and switchover volume, and on the March
day also holding time and back pressure ([settings per setting point](results/audit/skz_settings_by_group.csv)).
In the Main dataset (SKZ) a part is **bad** ("NOK" in the files) if it has sink marks or is a short shot. Dataset 2
(Polenta) has four classes from the light uniformity U₀ of each lens: **waste** (U₀ < 0.40), **acceptable**
(0.40–0.45), **target** (0.45–0.50) and **inefficient** (> 0.50).

---

## Results

All scores come from data the model did not learn from: unseen setting points (grouped cross-validation) or an unseen
day. A quick early test that mixed parts of the same setting point into training and test gave a fake 100 %.
[AUC](docs/GLOSSARY.md#auc) measures how well bad parts are ranked above OK parts (0.5 = chance, 1.0 = perfect);
balanced accuracy is the mean of the share of bad parts caught and the share of OK parts passed, after a threshold
tuned on the training data.

### OK or bad part

| Task | Result |
|---|---|
| Main dataset (SKZ), unseen setting points: bad part (sink marks or short shot) | AUC **0.96**, balanced accuracy **0.93** |
| Main dataset (SKZ), unseen setting points: sink marks / short shots on their own | AUC 1.00 / 0.94 |
| Dataset 2 (Polenta): waste vs acceptable lens, same machine settings | AUC **0.93** (rows I consider suspicious removed, see below) |
| Main dataset (SKZ), **unseen day or new material** | ranking still good (AUC 0.83–0.98), but the **threshold fails** (balanced accuracy 0.46–0.80) |

> **Caution.** In the Main dataset (SKZ) all ~12 parts of a setting point share one label. These results therefore show
> that **setting points that produce bad parts can be recognised** from machine signals — not that a single bad part
> can be caught in stable production. Dataset 2 (Polenta) is closer to that question, but its classes also partly
> follow the machine settings (see [data issues](#data-issues-found-in-my-reading)).

![Prediction of bad parts as more signals are added](results/figures/phase2_LBL_NOK_auc_ladder.png)

*Reading the figure:* inside each panel more signals are added from left to right (setpoints → per-cycle values →
temperature-control data, once with and once without the day-proxy signals → curves). Left panel: unseen setting
points; other panels: unseen day. "NOK" = bad part.

On the new ABS day the model still ranks the parts correctly, but all its scores are tiny, so a threshold learned on PP
calls every ABS part OK. **A real system therefore needs a short recalibration per material and start-up**, using a few
inspected parts.

### Part weight

Part weight can be predicted to about ±0.5 g (parts weigh 86–113 g).

- **Within a day**, from machine curves (screw position, screw rotation, clamp force): mean absolute error about 0.48 g.
- **On a new day with the same plastic (PP)**, physics beat machine learning: the injected mass from screw stroke and
  a [pVT model](docs/GLOSSARY.md#pvt-model) followed the real weight with r = 0.98 and an error of 0.5–1.0 g, while
  the ML models were off by several grams.
- Predicting the weight of ABS parts from PP data did not work at all.

![Part weight error](results/figures/phase2_partweight_mae_ladder.png)

### Which signals matter

I grouped every calculated value by the physical signal it comes from and asked repeatedly, always on unseen data:
*"If the logger may record only 3 signals, which 3 should it be?"*

![How often each signal is chosen](results/figures/phase4_signal_selection_heatmap.png)

*Reading the figure:* each percentage is how often a signal was among the 3 chosen. "Underfilled" = short shot;
"waste" = the lowest Polenta class; "not logged" = the dataset does not record that signal.

- **Melt pressure**, especially during holding, is the strongest general signal for bad parts: it shows how well the
  part is packed while it shrinks, and too little packing causes sink marks. In Dataset 2 (Polenta) the peak injection
  pressure separates waste from acceptable lenses.
- **Screw position** (cushion, injection and dosing stroke) → injected volume → part weight.
- **Cavity pressure** is the best signal for short shots, but needs a sensor in the mold.
- **Clamp force** works as a cheap stand-in for cavity pressure: the packed melt pushes the mold halves apart a little.
- **Mold and coolant temperature** (the supply–return difference shows the heat removed) matter for sink marks.
- Shop floor air, temperature-control pump values and most timers add nothing: they only identify the day or the
  setting point.
- **OK/bad** was predicted as well from per-cycle values (peak, cushion, holding level) as from curves;
  **part weight needs the full curves**.

### Better settings (Dataset 3, León)

I trained models that predict, from the six settings, the part weight, the energy per batch and whether a good part
(no heavy short shot) comes out, and searched for settings that hit the target weight of 5.645 g with low energy and a
short cycle (NSGA-II, 20 000 model evaluations).

| What the models can predict (random 5-fold CV) | Result |
|---|---|
| Part weight | error 0.041 g (constant guess: 0.220 g); 0.022 g on the paper's 7 machine-tested settings |
| Good part vs short shot / no part | AUC 0.995 |
| Energy per batch | error 5.4 Wh vs 6.2 Wh for a constant guess — settings explain only ~10 % |
| Weight variability within a batch | not predictable (no better than a constant guess) |

![Best trade-offs found](results/figures/phase5_tradeoffs.png)

- NSGA-II finds better trade-offs than random search with the same budget and than the best of the 1000
  already-tested settings (hypervolume 0.724 vs 0.700 vs 0.682).
- The suggestions lie in one region: melt temperature 187–190 °C, injection pressure 22–24 bar, back pressure
  22–23 bar, holding pressure 8–16 bar, short holding time. Two of them are almost identical to a setting the paper
  re-ran on the machine, which measured 5.636 g.
- The model points to a **region**, not an exact setting: its uncertainty there is about ±0.1–0.17 g. Energy can
  hardly be traded off on this data, and the paper's variability limit cannot be enforced because variability is not
  predictable from the settings. Details: [Phase 5 note](results/PHASE5_SUMMARY.md).

### Data issues found (in my reading)

These are my observations from reading the data, not a judgment of the dataset authors. Evidence:
[data audit notes](results/audit/PHASE1_SUMMARY.md).

- **Main dataset (SKZ): labels describe the setting point, not the part** (see the caution above).
- **Main dataset (SKZ): five recorded setpoints look wrong** — e.g. holding pressure recorded as 200 bar where the
  measured value was 60 bar. The measured values agree with the published experiment plan, so I used the plan's
  values. This changed the results substantially.
- **Some signals only identify the day.** Shop floor humidity stayed at 70 % all day on one day, and oil temperature
  rises all day as the machine warms up. A model can use them to "recognise the day", which looks good but means
  nothing.
- **Dataset 2 (Polenta): the file is sorted by quality class**, not by time, and many waste rows look synthetic: they
  contain values with more decimal places than the machine records ([evidence](results/audit/audit_polenta_leon.txt)).
  I report results without those rows.
- **Dataset 2 (Polenta): cycle time differs between groups of classes** — waste and acceptable lenses at about 74.8 s,
  target and inefficient lenses at about 75.7 s — so part of the 4-class result is the model recognising the machine
  settings ([evidence](results/PHASE4_SUMMARY.md)).

---

## Plan for my own data collection

```mermaid
flowchart TB
    M["Machine + data logger<br/>one record per machine cycle<br/>(cycle number, time, signals, curves)"] --> J
    M -->|part comes out| L["Link the part to its cycle<br/>tray slot · counter · code on the part"]
    L --> I["Inspection station<br/>wait a fixed time → weigh → look → photo<br/>→ result: OK or bad, which defect, how bad"]
    I --> J["Match each part's result<br/>to its machine cycle"]
    J --> T["One table:<br/>machine signals + part result"]
    T --> V["Model, tested on days it has not seen<br/>+ daily recalibration with reference parts"]
    style L stroke:#eda100,stroke-width:3px
    style I stroke:#eda100,stroke-width:3px
```

Details — signals, linking parts to cycles, labelling rules, experiment plan:
**[docs/DATA_COLLECTION_PLAN.md](docs/DATA_COLLECTION_PLAN.md)**.

---

## Open questions

- **Clamp force instead of a cavity pressure sensor:** is that reliable in practice, and does it depend on a toggle or
  hydraulic clamp, mold size or number of cavities?
- **Linking each part to its machine cycle:** how do shops do this today, and is a counter or date insert in the mold,
  or a printed code, realistic?
- **Getting data from a shop:** what would make it easy and worthwhile for a shop to let a machine be logged for a few
  days and parts be labelled?

---

## Limits

- **Desk study on public data; not yet validated on a real machine.**
- Each dataset comes from **one machine and one mold**; nothing here is shown to transfer to another mold.
- The Main dataset (SKZ) has only **47 setting points**, many at extreme ends of the process window.
- **Shuffling check:** with randomly shuffled OK/bad labels ([shuffling check](docs/GLOSSARY.md#shuffling-check), 20
  runs) the AUC was 0.51 on average, about 0.64 or below in 19 runs and 0.73 once — purely by luck. In this dataset
  an AUC around 0.65 means nothing; only scores clearly above it show a real pattern.
- **AUC 1.00 for sink marks is not evidence of a perfect detector.** All 12 sink-mark setting points come from the two
  December days and sit at corners of the experiment plan: on 7 Dec every setting point with the day's lowest holding
  pressure (60 bar) had sink marks, and on 15 Dec every one combining the lowest holding pressure (200 bar) with the
  highest mold temperature (80 °C). The setpoints alone already give AUC 0.97, so the model mainly recognises these
  extreme settings; sink marks at normal settings are not tested.
- Dataset 2 (Polenta) has **no time stamps**, and part of its waste class looks synthetic in my reading; I report the
  numbers without those rows.
- "Important for the model" is **not proof of cause**. The physics explanations fit the data but were not tested by
  dedicated experiments.
- Setting suggestions (Goal 3) are **hypotheses** until they are run on a machine; energy and weight variability are
  barely or not predictable from the six settings of Dataset 3 (León).

---

## Technical notes

Working notes written during the analysis:
[Phase 1 – data audit](results/audit/PHASE1_SUMMARY.md) · [Phase 2 – OK/bad and weight prediction](results/PHASE2_SUMMARY.md) ·
[Phase 3 – production check](results/PHASE3_SUMMARY.md) · [Phase 4 – which signals matter](results/PHASE4_SUMMARY.md) ·
[Phase 5 – better settings](results/PHASE5_SUMMARY.md).
Glossary of terms: [docs/GLOSSARY.md](docs/GLOSSARY.md).

---

## How to run the code

```bash
# Python 3.11+ (developed with 3.13)
python -m venv .venv
.venv\Scripts\activate                  # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-lock.txt    # optional: the exact versions used for the results
pip install -e ".[dev]"                 # installs the imqai package + pytest and ruff
```

### Quick look without the data (under a minute)

```bash
python scripts/make_figures_from_tables.py   # rebuilds the report figures from results/tables into preview/
pytest                                       # tests on synthetic data: no-leak splits, threshold tuning, curve features
ruff check .
```

### Getting the data

The raw data is **not** in this repository (licences and size). Download it and place it in a `data/` folder in the
repository root (ignored by git). To keep the data elsewhere, set `IMAI_DATA_ROOT` to a folder with the same layout.

| Dataset | Source | Path under `data/` (or `IMAI_DATA_ROOT`) |
|---|---|---|
| Main dataset (SKZ), version 2 | B2SHARE (EUDAT), record `k0v7s-jf859` | `skz/dataset_V2.parquet` (+ `skz/DataXplorer-Parameter_Names.xlsx`) |
| Dataset 2 (Polenta) | repository linked from the paper, [doi:10.3390/info13060272](https://doi.org/10.3390/info13060272) | `polenta/data.csv` |
| Dataset 3 (León) | [Zenodo, doi:10.5281/zenodo.20309380](https://doi.org/10.5281/zenodo.20309380) (`Dataset.csv`, renamed) | `leon/LeonPP.csv` |

### Scripts (run from the repository root, in this order)

| Step | Script | Time |
|---|---|---|
| Data audit (Phase 1) | `scripts/audit_skz.py`, `scripts/audit_polenta_leon.py` | seconds |
| Phase 2 | `scripts/phase2_skz_classification.py`, `phase2_skz_regression.py`, `phase2_report.py` | ~35 min on 12 cores |
| Phase 3 | `scripts/phase3_polenta.py`, `phase3_report.py` | ~12 min |
| Phase 4 | `scripts/phase4_skz.py`, `phase4_polenta.py`, `phase4_polenta_waste_vs_acceptable.py`, `phase4_logger_check.py`, `phase4_report.py` | ~30 min |
| Phase 5 | `scripts/phase5_leon_surrogates.py`, `phase5_leon_optimise.py`, `phase5_report.py` | ~6 min |

All random seeds are fixed, so every table and figure in `results/` can be regenerated.

### Repository layout

```
src/imqai/  loading the data, calculating values from the curves, models and validation, signal grouping
scripts/    one script per step; each writes to results/
tests/      pytest tests on synthetic data (run in CI on Python 3.11 and 3.13)
results/    technical notes (*.md), tables (csv), figures (png)
docs/       glossary and the data collection plan for my own dataset
```

---

## Credits

- Main dataset (SKZ): SKZ – Das Kunststoff-Zentrum and Fraunhofer IPA, project "ProBayes" (dataset version 2 and data
  description).
- Dataset 2 (Polenta): A. Polenta, S. Tomassini, N. Falcionelli, P. Contardo, A. F. Dragoni, P. Sernani, *A Comparison
  of Machine Learning Techniques for the Quality Classification of Molded Products*, Information 13(6):272, 2022.
- Dataset 3 (León): J. Pérez-González et al., *Multi-Objective optimization of injection molding parameters: an
  experimental SHAP-Guided memetic NSGA-II approach*, Int. J. Adv. Manuf. Technol., 2026; dataset on Zenodo
  (CC BY 4.0).

Code written with Claude (Anthropic) as a coding assistant; the study design, validation choices and interpretation
are mine.

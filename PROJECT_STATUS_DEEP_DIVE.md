# Deep Dive: PROJECT_STATUS.md, from §3.2 to the end

**Companion to:** [PROJECT_STATUS.md](PROJECT_STATUS.md)
**Written:** 2026-11-03
**Covers:** §3.2 (leakage-safe pipeline) to §6 (order of work)
**How to use this file:** each part below matches one section of PROJECT_STATUS.md. Every part follows the same pattern: what the section claims, how the code actually does it (with file and line references), why it matters for the paper, and what to watch out for. Boxes marked **🔍 Code check** are things I found by reading the source that PROJECT_STATUS.md does not say, or says slightly wrongly. Read those carefully: a reviewer could find them too.

---

## Table of contents

- [Part 0: The five ideas you need first](#part-0-the-five-ideas-you-need-first)
- [Part 1: §3.2 Leakage-safe data pipeline](#part-1-32-leakage-safe-data-pipeline)
- [Part 2: §3.3 Feature engineering](#part-2-33-feature-engineering)
- [Part 3: §3.4 Models and class-imbalance handling](#part-3-34-models-and-class-imbalance-handling)
- [Part 4: §3.5 Rule-based trajectory detector](#part-4-35-rule-based-trajectory-detector)
- [Part 5: §3.6 Evaluation metrics and figures](#part-5-36-evaluation-metrics-and-figures)
- [Part 6: §3.7 Applications](#part-6-37-applications)
- [Part 7: §3.8 The 14 bugs already fixed](#part-7-38-the-14-bugs-already-fixed)
- [Part 8: §3.9 Last recorded results](#part-8-39-last-recorded-results)
- [Part 9: §4.1 Label leakage, the critical blocker](#part-9-41-label-leakage-the-critical-blocker)
- [Part 10: §4.2 Lead-time analysis](#part-10-42-lead-time-analysis)
- [Part 11: §4.3 NEWS2 clinical baseline](#part-11-43-news2-clinical-baseline)
- [Part 12: §4.4 Statistical rigour](#part-12-44-statistical-rigour)
- [Part 13: §4.5 and §4.6 Ensemble and rule-based detector](#part-13-45-and-46-ensemble-and-rule-based-detector)
- [Part 14: §4.7 Nice-to-haves](#part-14-47-nice-to-haves)
- [Part 15: §4.8 Housekeeping](#part-15-48-housekeeping)
- [Part 16: §5 Paper writing](#part-16-5-paper-writing)
- [Part 17: §6 Order of work, and why that order](#part-17-6-order-of-work-and-why-that-order)
- [Part 18: Summary of code findings](#part-18-summary-of-code-findings)
- [Glossary](#glossary)
- [Self-check questions](#self-check-questions)

---

## Part 0: The five ideas you need first

Everything from §3.2 onward rests on five ideas. If these are clear, the rest of the document reads easily.

### 0.1 A trajectory is a sequence, not a reading

A single heart-rate reading of 110 bpm tells you little. The same 110 means very different things in a patient whose HR has been 105 all day (stable, probably their normal) and in a patient who went 72 → 85 → 98 → 110 over four hours (a steady climb, likely early deterioration). This project's whole premise is that the **shape** of the last 12 hours carries information a snapshot cannot.

### 0.2 Data leakage

**Leakage** is when, during training or evaluation, the model gets information it would not have at prediction time in real use. Leakage makes results look better than they will ever be in practice. In medical ML there are four common kinds, and this project has to deal with all four:

| Kind | What leaks | Example in this project |
|---|---|---|
| **Patient leakage** | The same patient appears in train and test | Window from patient 17 at hour 30 in train, window from hour 31 in test |
| **Temporal (look-ahead) leakage** | Future values are used to compute something about the present | Smoothing with a centred window; z-scoring with a mean over the whole stay |
| **Statistic leakage** | Statistics (means, scalers) are computed using test data | Fitting `StandardScaler` on all windows, test included |
| **Label leakage** | The inputs contain (almost) the very thing that defines the label | Label = "SBP < 90 at hour t", input includes SBP at hour t (§4.1) |

§3.2 is about the first three. §4.1 is about the fourth, and it's the one that still blocks the paper.

### 0.3 Window, stride and the label of a window

A **window** is a slice of consecutive hours for one patient. With `window_size=12` and stride (`window_step`) 1, a 40-hour patient yields windows covering hours [0–11], [1–12], …, [28–39], 29 windows in total. Each window gets **one** label: in this code, the label of the **last hour** inside the window ([feature_engineering.py:180](src/feature_engineering.py#L180)).

### 0.4 Class imbalance

Most ICU hours are not "deteriorating" hours. If 95% of windows are negative, a model that always says "no" is 95% accurate and completely useless. Everything about `class_weight`, `scale_pos_weight` and `pos_weight` (Part 3) exists to stop models from taking that lazy shortcut.

### 0.5 Detection vs early prediction

- **Detection:** "Is the patient deteriorating *now*?"
- **Early prediction:** "Will the patient deteriorate in the next *H* hours?"

The paper's claim is about early prediction ("hours earlier than snapshot methods"). The current labels only support detection. That gap is the label-leakage problem in §4.1.

---

## Part 1: §3.2 Leakage-safe data pipeline

> **Status file says:** patient-level split before preprocessing; resampling auto-detected; gap filling ffill → bfill → patient mean; causal smoothing; per-patient z-score from a baseline window.

The order of operations in [main.py](main.py) is:

```
load_physionet_2019()            data_adapter.py:69     read 20,027 .psv files, map columns, ffill/bfill vitals
apply_deterioration_labels()     data_adapter.py:264    overwrite SepsisLabel with threshold labels   ← §4.1 problem
patient_level_split()            data_adapter.py:311    70 / 10 / 20 by patient
ICUPreprocessor.process()        preprocessing.py:230   called separately on train, val and test:
    resample_per_patient()       preprocessing.py:36       1 h grid, ffill/bfill
    handle_missing_values()      preprocessing.py:204      ffill, then split-wide mean
    smooth_vitals()              preprocessing.py:102      causal rolling mean, window 3
    copy to *_raw columns        preprocessing.py:255      keep un-normalised values
    normalize_per_patient()      preprocessing.py:129      z-score using first 12 h of each patient
create_sliding_windows()         feature_engineering.py:137  per split
create_sequence_data()           feature_engineering.py:313  per split
```

The key design principle: **split first, then do anything that computes a statistic.** Let's take each step in turn.

### 1.1 Patient-level split

**Code:** `patient_level_split()` in [data_adapter.py:311-383](src/data_adapter.py#L311-L383), called from [main.py:104](main.py#L104).

**What it does.**
1. Collapses each patient to one label: `patient_label = max(label over the stay)`, so a patient is "positive" if *any* hour is positive ([data_adapter.py:340](src/data_adapter.py#L340)).
2. Shuffles positive patients and negative patients separately (this is **stratification**, which keeps the positive-patient ratio similar across splits).
3. Takes 20% for test, 10% for validation and the remaining 70% for training, within each group.
4. Selects every row of each patient into exactly one split.

**Why patient-level and not window-level?** Consecutive windows from the same patient overlap by 11 of 12 hours. If window [10–21] is in training and window [11–22] is in test, the model has effectively seen the test example already. Worse, each patient has idiosyncrasies (a naturally high resting HR, a specific BP cuff bias) that the model can memorise. A window-level split measures "how well can you recognise patients you've met", not "how well do you generalise to new patients". In the docstring of [ml_models.py:44-47](src/ml_models.py#L44-L47), an earlier run saw AUC inflated by roughly 0.5 from exactly this. That's bug #9 in §3.8.

**A second, internal split.** The ML models (LR/RF/XGB/LGBM) get train+val windows concatenated ([main.py:152-154](main.py#L152-L154)), and `MLBaselines.prepare_data()` splits *those* again 80/20 **by patient** ([ml_models.py:60-73](src/ml_models.py#L60-L73)). So for ML models:

```
70% train patients + 10% val patients   →  80% inner-train / 20% inner-test (by patient)
20% test patients                        →  final held-out evaluation (test_metrics)
```

The DL models use the 70/10/20 split directly: train to fit, val for early stopping, test to report.

> **🔍 Code check: which numbers end up in the report?**
> `MLBaselines` stores two sets of metrics per model: `'metrics'` (inner 20% split) and `'test_metrics'` (the real 20% held-out test patients, [main.py:177-181](main.py#L177-L181)). But `generate_summary_report()` reads `result['metrics']` ([evaluation.py:278](src/evaluation.py#L278)), and so do the ROC and confusion-matrix plots ([evaluation.py:48-50](src/evaluation.py#L48-L50), [:92](src/evaluation.py#L92)). So in `summary_report.txt` the **ML rows are measured on the inner split** while the **LSTM/GRU rows are measured on the held-out test set**, and the **ensemble** uses `test_metrics`. The rows of the §3.9 table are not measured on the same patients. When you re-run after the label fix, make every row use the same held-out test patients.

**Stratification caveat.** The stratification is on *patient* label, which is "ever positive". With the current threshold labels, almost every ICU patient breaches *some* threshold at *some* hour (one SpO2 reading of 93 is enough), so nearly all patients may be "positive" and stratification does little. With `SepsisLabel` (Option A in §4.1) roughly 9% of patients are positive and stratification matters a lot. That's the case it was designed for.

### 1.2 Resampling

**Code:** `resample_per_patient()` in [preprocessing.py:36-100](src/preprocessing.py#L36-L100); interval chosen at [main.py:116](main.py#L116).

**What it does.** Puts every patient on a regular time grid. For each patient:
- vitals: `resample(interval).mean()`, then `ffill().bfill()` ([preprocessing.py:59-60](src/preprocessing.py#L59-L60));
- label: the mode in each bin ([preprocessing.py:63-65](src/preprocessing.py#L63-L65));
- labs: mean per bin, then `ffill().bfill()` ([preprocessing.py:75-77](src/preprocessing.py#L75-L77));
- lab-measured flags: `max` per bin, so a 1 survives;
- age: carried through.

**Why 1 h for PhysioNet?** PhysioNet 2019 is already hourly: one row = one hour of ICU stay. Resampling it to 5 minutes would create 12 identical copied rows per real hour. The model learns nothing new, windows take about 12× longer to build, and `window_size=12` would mean 1 hour instead of 12. The comment at [main.py:113-118](main.py#L113-L118) explains this.

**Timestamps are synthetic.** PhysioNet files have no clock time. The loader builds `2024-01-01 00:00`, `01:00`, … per patient ([data_adapter.py:113-117](src/data_adapter.py#L113-L117)). That's fine because only *relative* time matters, but it means you cannot study time-of-day effects. PhysioNet's own `ICULOS` column (ICU length of stay in hours) is the real time index if you ever need it.

**Why resample at all if data is already hourly?** The loader drops rows where *all six vitals* are missing ([data_adapter.py:150](src/data_adapter.py#L150)) **after** timestamps were assigned. That creates holes in the time grid. Resampling to 1 h puts those hours back (as NaN, then filled), so "12 rows" really means "12 hours" again.

### 1.3 Gap filling

**Code:** in three places.
1. Loader, vitals, per patient: `ffill().bfill()` ([data_adapter.py:154-157](src/data_adapter.py#L154-L157)).
2. Resampler, per patient: `ffill().bfill()` again for vitals and labs ([preprocessing.py:60](src/preprocessing.py#L60), [:77](src/preprocessing.py#L77)).
3. `handle_missing_values()`: `ffill` on the whole frame, then `fillna(df.mean())` ([preprocessing.py:217-226](src/preprocessing.py#L217-L226)).

**Forward fill** copies the last known value forward: "HR was 88 at 03:00 and nothing was recorded at 04:00, so assume it's still 88." This is **causal**: it only uses the past, and it matches clinical practice (the last charted value is the current belief).

**Back fill** copies the *next* known value *backwards*: "SpO2 wasn't recorded at 00:00–02:00 but was 97 at 03:00, so fill 97 into 00:00–02:00." That is **not causal**. It uses a future value to fill the past.

> **🔍 Code check: back-fill is a small look-ahead leak, and the last step isn't a patient mean.**
> 1. **bfill** only affects the *leading* gap of each patient (values before the first measurement), because ffill already covered every other gap. For vitals that's usually the first hour or two, which is minor. For **labs** it's bigger: a lactate drawn at hour 20 is copied back to hours 0–19 ([preprocessing.py:77](src/preprocessing.py#L77)). The `lactate_last` feature for a window at hour 5 then contains a measurement that won't exist for another 15 hours. With `SepsisLabel` (Option A), where lactate is a strong sepsis marker, this could inflate results. Safer: ffill only, and for the leading gap use a fixed population value (e.g. the training-set median) plus the `*_measured` flag set to 0.
> 2. **"Then patient mean"** in PROJECT_STATUS.md isn't what the code does. `df.fillna(df.mean(numeric_only=True))` at [preprocessing.py:226](src/preprocessing.py#L226) fills with the **mean of the whole split** (all patients in train, or all in test). Since `process()` runs separately on the test split, the test set gets filled with the test-set mean, which is a small statistic leak. In practice it rarely fires (only for patients with a column that is *entirely* missing, e.g. no lactate ever), but it should be the **training-set** mean or median, saved and reused for val/test.
> 3. **Labels are computed on filled values.** `apply_deterioration_labels()` runs after the loader's ffill/bfill, so an hour with no recorded SpO2 can be labelled "deteriorating" because of a value copied from another hour. This becomes irrelevant if you switch to `SepsisLabel`.

**Why it matters for the paper.** The Methods section must state the imputation strategy exactly. Reviewers in clinical ML specifically look for back-fill, because it's the most common hidden look-ahead.

### 1.4 Causal smoothing

**Code:** `smooth_vitals()` in [preprocessing.py:102-127](src/preprocessing.py#L102-L127).

```python
df.loc[group_idx, vital].rolling(window=3, center=False, min_periods=1).mean()
```

**What it does.** Each hour's value becomes the average of that hour and the two previous hours. With `min_periods=1`, the first hour is its own average and the second is the average of two.

**Why causal (`center=False`)?** A centred rolling mean of width 3 at hour *t* averages *t−1, t, t+1*, so it uses the next hour's value. At prediction time you don't have hour *t+1*. Worked example, an SpO2 crash at hour 5:

| Hour | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Raw SpO2 | 97 | 97 | 96 | 97 | **86** | 85 |
| Centred mean | 97 | 96.7 | 96.7 | **93.0** | 89.3 | — |
| Causal mean | 97 | 97 | 96.7 | 96.7 | **93.3** | 89.3 |

With centring, hour 4 already "knows" about the crash (93.0). A model trained on that would appear to predict the crash an hour early, which is pure leakage. This was bug #5.

**Trade-off.** Causal smoothing adds a lag: the smoothed series reacts roughly one hour late. That's the honest cost of smoothing in real time, and it's one reason the window is 12 h (long enough that a 1 h lag is small).

### 1.5 Per-patient z-score using a baseline window

**Code:** `normalize_per_patient()` in [preprocessing.py:129-181](src/preprocessing.py#L129-L181), called with `baseline_window=12` at [main.py:123-125](main.py#L123-L125).

**What it does.** For each patient and each vital:

```
mean_p, std_p = mean and std of the patient's FIRST 12 hours
z(t)          = (value(t) − mean_p) / std_p        for every hour t of the stay
```

If `std_p` is 0 or NaN (e.g. constant values after filling), it uses 1.0.

**Why per patient?** People have different normals. A resting HR of 95 is normal for some patients and alarming for others. A z-score says "how unusual is this *for this person*", which is exactly what "deviation from baseline" means.

**Why only the first 12 hours, not the whole stay?** Bug #8. Suppose a patient is stable at HR 80 for 30 hours, then climbs to 130 for the last 10. A whole-stay mean is about 92, so the stable hours get **negative** z-scores ("below normal") and the deterioration looks smaller than it is. Worse, the normalisation of hour 5 now depends on what happens at hour 35, which is look-ahead. With a first-12-hours baseline, hour *t* is normalised only with information available from hour 12 onward.

> **🔍 Code check: three subtleties about the baseline.**
> 1. **For hours 0–11, the baseline still includes "future" hours.** At hour 3 the mean uses hours 0–11. Any window ending before hour 12 has a small look-ahead. A strict fix is an expanding baseline (mean of hours 0…t until t = 12) or simply discarding windows that end before hour 12. The second is simpler and also easy to defend in a paper ("predictions begin after a 12-hour baseline period").
> 2. **The comment in main.py is misleading.** [main.py:101-102](main.py#L101-L102) says "normalization stats are computed only on training patients". In fact `process()` is called with `fit=True` for train, val *and* test ([main.py:123-125](main.py#L123-L125)). That's **correct** here, because the stats are per-patient: a test patient's first 12 hours are legitimately available when predicting for that patient. But the comment's explanation is wrong. The real cross-patient statistic, `StandardScaler`, is fit only on the inner training split ([ml_models.py:82](src/ml_models.py#L82)). Write it in the paper the second way.
> 3. **If a patient arrives already deteriorating**, their baseline *is* the abnormal state, and later z-scores look "normal". That's why the raw (un-normalised) values are kept too (next point).

**Why also keep raw values?** Right before z-scoring, the smoothed values are copied to `heart_rate_raw`, `spo2_raw`, etc. ([preprocessing.py:255-256](src/preprocessing.py#L255-L256)). z-scores capture *change relative to the person*; raw values capture *absolute severity*. An SpO2 of 85 is dangerous whatever the patient's baseline. Both views feed the models (Part 2).

### 1.6 Summary: what 3.2 achieves and what it doesn't

| Leak type | Handled? | Where |
|---|---|---|
| Patient leakage | ✅ Yes | `patient_level_split`, plus patient-level inner split |
| Look-ahead in smoothing | ✅ Yes | `center=False` |
| Look-ahead in normalisation | ✅ Mostly | first-12h baseline; first 11 hours still slightly leaky |
| Look-ahead in imputation | ⚠️ Partly | bfill (leading gaps, especially labs) |
| Statistic leakage | ⚠️ Mostly | `StandardScaler` fit on train only; `fillna(mean)` uses split mean |
| **Label leakage** | ❌ **No** | §4.1, the critical one |

---

## Part 2: §3.3 Feature engineering

> **Status file says:** 12-hour windows, stride 1; 38-D vector: per vital slope, volatility and rate of change on z-scores plus mean/min/max on raw values; HR–BP correlation; baseline deviation; sequences for DL.

**Code:** `TrajectoryFeatureEngineer` in [feature_engineering.py](src/feature_engineering.py).

> **🔍 Code check: the vector is 54-D, not 38-D.**
> `_extract_window_features()` ([feature_engineering.py:197-279](src/feature_engineering.py#L197-L279)) adds lab and demographic features after the 38 vital features, and the saved `models/feature_names.pkl` has **54** names:
>
> | Group | Count |
> |---|---|
> | 6 vitals × (slope, volatility, roc, mean_raw, min_raw, max_raw) | 36 |
> | `hr_bp_correlation`, `baseline_deviation` | 2 |
> | 5 labs (WBC, lactate, glucose, creatinine, BUN) × (last, slope) | 10 |
> | 5 lab measurement frequencies | 5 |
> | age | 1 |
> | **Total** | **54** |
>
> Update §3.3 of PROJECT_STATUS.md and describe all 54 in the paper. The lab features matter: lactate and WBC are sepsis markers, so they become especially important once you switch to `SepsisLabel`, and so does the bfill issue in 1.3.

### 2.1 Sliding windows

[feature_engineering.py:137-195](src/feature_engineering.py#L137-L195). For each patient with at least 12 rows, it takes every 12-row slice (stride 1), computes the feature vector, and labels it with the label at the **last** row ([:180](src/feature_engineering.py#L180)). Patients with fewer than 12 hours of data contribute **no** windows. That's a cohort exclusion, and it belongs in the paper's cohort-flow diagram (§5.3).

**Why stride 1?** It gives the most training examples and mimics real use, where a prediction is made every hour. The downside is that consecutive windows are almost identical, so they are **not independent samples**. That's one reason confidence intervals must be computed by resampling *patients*, not windows (Part 12).

### 2.2 The per-vital features

For each of the 6 vitals, inside one 12-hour window:

| Feature | Computed on | Formula | Clinical meaning |
|---|---|---|---|
| `slope` | z-score | slope of the least-squares line through the 12 points (`np.polyfit`) | Is it trending up or down, and how fast (SD per hour)? |
| `volatility` | z-score | standard deviation of the 12 points | How unstable or jumpy is it? |
| `roc` | z-score | mean of (x[t+1] − x[t]) / x[t] over non-zero x[t] | Average relative step change |
| `mean_raw` | raw | mean | Average absolute level |
| `min_raw` | raw | minimum | Worst low point (matters for SpO2 and BP) |
| `max_raw` | raw | maximum | Worst high point (matters for HR, RR, temperature) |

**Why z-scores for shape and raw values for level?** z-scored means cluster around 0 for every patient (that's what z-scoring does), so a z-scored mean can't tell HR 70 from HR 130. Raw values can. The reverse is true for slopes: a raw slope of +5 bpm/h means more for a patient with a tight baseline than for one who naturally swings. The comment at [feature_engineering.py:213-216](src/feature_engineering.py#L213-L216) says this.

> **⚠️ A known weakness of `roc` on z-scores.** z-scores are often near zero, and dividing by a number near zero explodes. The code guards exact zeros ([:72-76](src/feature_engineering.py#L72-L76)) but not values like 0.001. Expect occasional huge `roc` values. Tree models don't mind; Logistic Regression may. A reviewer-friendly alternative is plain mean difference, `np.mean(np.diff(z))`, which is well-behaved and means the same thing.

### 2.3 Cross-vital and baseline features

- **`hr_bp_correlation`** ([:94-112](src/feature_engineering.py#L94-L112)): Pearson correlation of z-scored HR and SBP within the window. Rationale: in shock, HR rises *as* BP falls (negative correlation); healthy autoregulation looks different. NaN (e.g. constant values) is set to 0.
- **`baseline_deviation`** ([:239-248](src/feature_engineering.py#L239-L248)): mean absolute relative difference from the **first hour of the window**, not the patient's baseline. The name could mislead a reader: in the paper, call it "within-window deviation from window start". It's also computed on z-scores, so the same near-zero-division issue as `roc` applies.

### 2.4 Lab and demographic features

- `*_last`: last value in the window (after ffill/bfill, see 1.3).
- `*_slope`: slope over non-NaN values.
- `*_measurement_freq`: fraction of window hours in which the lab was actually drawn. This is a clever feature: clinicians order labs more often when worried, so measurement frequency is a signal of clinical concern ("informative missingness"). Some reviewers will ask whether it's a form of leakage (the model learns from clinicians' suspicion). The usual answer is that it's information available in real time, so it's legitimate, but you should mention it.
- `age`: constant per patient.

### 2.5 Sequences for deep learning

`create_sequence_data()` ([feature_engineering.py:313-353](src/feature_engineering.py#L313-L353)) produces a 3-D array of shape `(n_windows, 12, 12)`: 12 hours × (6 z-scored vitals + 6 raw vitals). No hand-made features; the LSTM/GRU learn their own. Note that the **DL models don't get the labs or age**, and the ML models do. That's a fair comparison only if you say so. An ablation adding labs to the DL input would answer "is the GRU better because of its architecture, or despite having less information?"

**Window alignment.** ML windows and DL sequences are built from the same rows in the same patient order (both iterate patients in sorted order, both use `range(n − 12 + 1)`), so `rf_proba[i]` and `lstm_proba[i]` refer to the same window. That's what makes the ensemble at [main.py:317](main.py#L317) valid. If you ever change one function, keep this alignment, or the ensemble silently becomes nonsense. The length check at [main.py:316](main.py#L316) only catches *different counts*, not misalignment.

---

## Part 3: §3.4 Models and class-imbalance handling

This section also covers the three terms in your Learn.md: `class_weight='balanced'`, `scale_pos_weight`, and `BCEWithLogitsLoss(pos_weight=…)`.

### 3.1 The imbalance problem, concretely

Say the training set has 100,000 windows: 90,000 negative and 10,000 positive. A model that outputs "negative" for everything:
- accuracy = 90% (looks great);
- recall = 0% (catches no deteriorating patient);
- loss is already fairly low, so gradient descent has little reason to change.

Every model in this project gets a correction that **makes each positive example count more** during training, so that missing a positive costs as much in total as misclassifying all the negatives.

### 3.2 `class_weight='balanced'` (Logistic Regression and Random Forest)

**Code:** [ml_models.py:104-108](src/ml_models.py#L104-L108), [:120-126](src/ml_models.py#L120-L126).

scikit-learn computes a weight per class:

```
weight_c = n_samples / (n_classes × n_samples_in_class_c)
```

With 90,000 negatives and 10,000 positives:
- weight_neg = 100,000 / (2 × 90,000) ≈ **0.556**
- weight_pos = 100,000 / (2 × 10,000) = **5.0**

So each positive counts 9× as much as each negative (5.0 / 0.556 = 9 = 90,000 / 10,000), and the two classes contribute equally in total (90,000 × 0.556 ≈ 10,000 × 5.0 ≈ 50,000).

- In **Logistic Regression**, each sample's log-loss term is multiplied by its class weight.
- In **Random Forest**, the weights enter the impurity (Gini) calculation when choosing splits, so a split that isolates positives looks more valuable.

### 3.3 `scale_pos_weight` (XGBoost and LightGBM)

**Code:** [ml_models.py:143-154](src/ml_models.py#L143-L154), [:172-181](src/ml_models.py#L172-L181).

```python
scale_pos_weight = neg / pos      # e.g. 90,000 / 10,000 = 9.0
```

Gradient boosting builds trees on the **gradients and hessians** of the loss. `scale_pos_weight` multiplies the gradient and hessian of every positive sample by that number. The effect is the same as `class_weight='balanced'` in relative terms: one positive counts 9× one negative. (The only difference is that the negatives stay at weight 1 instead of 0.556. Only the ratio matters.)

Two side notes:
- XGBoost is set to `eval_metric='aucpr'` ([:157](src/ml_models.py#L157)), but no eval set is passed to `fit()`, so this setting has no effect here. It would matter only with early stopping on a validation set.
- `use_label_encoder=False` is deprecated in recent XGBoost and may print a warning; it's harmless.

### 3.4 `BCEWithLogitsLoss(pos_weight=…)` (LSTM, GRU, BiLSTM, Transformer)

**Code:** [dl_models.py:103-109](src/dl_models.py#L103-L109); the ratio is computed in [main.py:214-216](main.py#L214-L216).

**Step 1: logits.** The network's last layer outputs a raw number *z* (a **logit**), which can be any real number. The probability is `p = sigmoid(z) = 1 / (1 + e^(−z))`.

**Step 2: binary cross-entropy (BCE).** For a true label *y* ∈ {0, 1}:

```
BCE = −[ y·log(p) + (1 − y)·log(1 − p) ]
```

If *y* = 1 and the model says *p* = 0.9, the loss is −log 0.9 ≈ 0.105 (small). If it says *p* = 0.1, the loss is −log 0.1 ≈ 2.30 (large).

**Step 3: "with logits".** `BCEWithLogitsLoss` takes *z* directly and combines sigmoid + BCE in one numerically stable formula. Computing `sigmoid` first and then `log` can produce `log(0) = −∞` for large |z|; the combined version avoids that. That's why the model outputs raw logits and `torch.sigmoid` is applied only at evaluation ([dl_models.py:292](src/dl_models.py#L292)).

**Step 4: `pos_weight`.** It multiplies only the positive term:

```
loss = −[ pos_weight · y·log(p) + (1 − y)·log(1 − p) ]
```

With `pos_weight = 9`, missing a positive costs 9× as much. Same idea as the other two methods.

> **🔍 Code check: `pos_weight` is capped at 15.**
> [dl_models.py:103-106](src/dl_models.py#L103-L106): `MAX_POS_WEIGHT = 15`, with a comment that 10 gave all-negative and 20 gave all-positive predictions on an earlier dataset. That's an empirical tuning choice and needs to be stated in the paper. After switching to `SepsisLabel` the true ratio will be roughly 40:1, so the cap will apply and the DL models will be *less* rebalanced than the tree models. That's fine, but say so, and keep the cap decision based on the **validation** set only.

### 3.5 Why the 0.5 threshold is a problem with re-weighting

All models turn probability into a yes/no with **> 0.5** ([dl_models.py:296](src/dl_models.py#L296); sklearn's `predict()` does the same). Re-weighting shifts the model's probabilities upward for positives, so "0.5" no longer means "50% chance". The scores are useful for **ranking** (AUC, AUPRC are unaffected by the threshold), but F1, precision and recall at 0.5 are somewhat arbitrary.

Better practice for the paper:
1. Pick the threshold on the **validation** set (e.g. the one that maximises F1, or that reaches 80% sensitivity).
2. Apply that same threshold on the test set.
3. Report it.

This also connects to calibration (Part 14): re-weighted models are poorly calibrated by design.

### 3.6 The models themselves, briefly

| Model | One-line intuition | Strength here | Weakness here |
|---|---|---|---|
| **Logistic Regression** | Weighted sum of features → sigmoid | Interpretable coefficients; a sanity baseline | Can't model interactions (e.g. "high HR *and* low BP") |
| **Random Forest** (200 trees, depth 10) | Average of many decision trees, each on random rows/features | Handles interactions and scale; robust | Probabilities poorly calibrated; big |
| **XGBoost** (300 trees, depth 6, lr 0.05) | Trees added one by one, each fixing the previous errors | Usually the strongest tabular model | Needs tuning; can overfit |
| **LightGBM** | Same idea, faster histogram-based trees | Speed on large data | Same as XGBoost |
| **LSTM** (128 hidden, 2 layers) | Recurrent network with gates that decide what to remember across hours | Learns its own temporal features | Needs more data; less interpretable |
| **GRU** | Simpler LSTM (2 gates instead of 3) | Fewer parameters, often trains better on modest data | Same as LSTM |
| **BiLSTM** | LSTM reading the window forwards *and* backwards | Sees the whole window at once | Fine *within* the window (all 12 hours are in the past at prediction time), so not a leak, but costs more for little gain |
| **Transformer** | Attention: every hour looks at every other hour | State of the art on long sequences | 12 steps is short; data-hungry |

**Early stopping (patience 15):** DL training stops when validation loss hasn't improved for 15 epochs, and the best weights are kept. This uses the **validation** patients, which is why they must not be the test patients.

---

## Part 4: §3.5 Rule-based trajectory detector

**Code:** `TrajectoryBasedDetector` in [trajectory_logic.py](src/trajectory_logic.py), run at [main.py:282-289](main.py#L282-L289).

This is the "interpretable" model: no training, just clinically motivated rules. It's also the piece closest to the paper's novel claim (adaptive baselines, directional thresholds, clinical weights, sustained deviation), so it's worth understanding exactly.

### 4.1 The algorithm step by step

For one patient, sorted by time:

**Step 1: baseline.** From the first `baseline_window = 12` records, compute the mean and standard deviation of each vital ([:74-94](src/trajectory_logic.py#L74-L94)).

**Step 2: for each hour *i* from 12 onward**, look at the short window of hours *i−3 … i* (4 rows; `instability_window=3` gives `iloc[i−3 : i+1]`, [:148](src/trajectory_logic.py#L148)).

**Step 3: per-vital abnormality score.** For each vital, compute signed z-scores against the baseline and count the fraction of the 4 hours that are abnormal *in the dangerous direction* ([:96-130](src/trajectory_logic.py#L96-L130)):

| Vital | Abnormal if | Threshold (SD) | Weight |
|---|---|---|---|
| SpO2 | z < −2.0 (drops) | 2.0 | **3.0** |
| Systolic BP | z < −2.0 (drops) | 2.0 | 2.5 |
| Diastolic BP | z < −2.0 (drops) | 2.0 | 2.0 |
| Resp. rate | z > +2.0 (rises) | 2.0 | 2.0 |
| Heart rate | z > +1.5 (rises) | 1.5 | 1.5 |
| Temperature | \|z\| > 2.0 (either way) | 2.0 | 1.0 |

**Step 4: weighted instability score.**

```
instability(i) = Σ (abnormality_v × weight_v) / Σ weight_v       (weights sum to 12.0)
```

**Step 5: sustained deviation.** Hour *i* is flagged "deteriorating" if instability > `instability_threshold = 0.3` for at least `persistence_threshold = 2` consecutive hours ([:174-183](src/trajectory_logic.py#L174-L183)).

### 4.2 Worked example

Hour 30, window = hours 27–30. Suppose:
- SpO2 was below −2 SD in 3 of the 4 hours → abnormality 0.75
- SBP below −2 SD in 2 of 4 → 0.50
- HR above +1.5 SD in 4 of 4 → 1.00
- everything else normal → 0

```
instability = (0.75×3.0 + 0.50×2.5 + 1.00×1.5) / 12.0
            = (2.25 + 1.25 + 1.50) / 12.0
            = 5.0 / 12.0 ≈ 0.417  > 0.3
```

If hour 29 was also above 0.3, hour 30 is flagged.

Notice how the weights change the outcome: HR alone fully abnormal gives only 1.5/12 = 0.125, which is *not* enough. SpO2 alone fully abnormal gives 3.0/12 = 0.25, still not enough. It takes **multiple vitals** going wrong together to cross 0.3. That's the intended "multi-vital instability" idea, and it's also why recall is low (0.28): single-system deterioration is missed.

### 4.3 Why each design choice exists

- **Directional thresholds** (bug #12): a *rising* SpO2 or a *dropping* HR in a tachycardic patient is usually recovery, not deterioration. The old symmetric `|z|` flagged recovery as danger.
- **Clinical weights** (bug #13): hypoxia (SpO2) and hypotension (BP) kill faster than mild fever. Weights roughly follow early-warning-score logic.
- **Persistence**: a single artefact (a loose probe reading SpO2 = 80) shouldn't fire an alarm. Requiring 2 consecutive hours cuts false alarms. This is the core answer to **alarm fatigue**.
- **Patient baseline**: same rationale as the z-score in Part 1.

> **🔍 Code check: the rule detector's F1 isn't comparable with the other models.**
> 1. **It's evaluated on all patients, including training ones.** It runs on `df_processed`, which is train + val + test concatenated ([main.py:131](main.py#L131), [:288](main.py#L288)). It has no trained parameters, so this isn't cheating exactly, but every other model is scored on the test patients only.
> 2. **It's scored per hour (row), not per window.** `compare_predictions()` compares row labels with row predictions ([trajectory_logic.py:307-308](src/trajectory_logic.py#L307-L308)). The first 12 hours of every patient are automatically predicted 0, yet many have label 1 under the threshold labels, so recall is pushed down.
> 3. **It runs on already z-scored values.** By this point, the vital columns have been overwritten with z-scores from `normalize_per_patient`. The detector then z-scores them *again* against its own baseline. Since both baselines are the first 12 hours, this is roughly equivalent, but it's confusing, and the comparison "z < −2 SD" is really "z of z". Running it on the `*_raw` columns would be cleaner and easier to explain.
> 4. **It also uses `np.std` (population SD) while preprocessing uses pandas `.std()` (sample SD).** A tiny difference, but worth making consistent.
>
> Fix: compute the detector's instability score per **window** (at the window's last hour) on the **test** patients only, so it sits in the same table on equal terms. Then report AUC/AUPRC too: the continuous `instability_score` is a ranking score, so AUC is well-defined.

### 4.4 Phenotypes

`identify_deterioration_phenotypes()` ([:253-290](src/trajectory_logic.py#L253-L290)) runs K-means (k=3) on the vitals of flagged hours to find "types" of deterioration (e.g. respiratory, cardiovascular, febrile). It's exploratory and not mentioned in PROJECT_STATUS.md. It could become a nice figure in the Discussion if the clusters are clinically interpretable, but it's not needed for the core claim.

---

## Part 5: §3.6 Evaluation metrics and figures

### 5.1 The confusion matrix: where every metric comes from

At a given threshold, every test window falls into one of four cells:

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | TN (true negative) | FP (false alarm) |
| **Actual 1** | FN (missed case) | TP (caught case) |

### 5.2 Threshold metrics

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | (TP+TN) / all | What fraction is correct? *Misleading with imbalance.* |
| Precision (PPV) | TP / (TP+FP) | When it alarms, how often is it right? |
| Recall (sensitivity) | TP / (TP+FN) | Of the patients who deteriorate, how many does it catch? |
| Specificity | TN / (TN+FP) | Of the stable ones, how many does it leave alone? |
| F1 | 2·P·R / (P+R) | One number balancing precision and recall |

**Clinical reading:** low precision means alarm fatigue (nurses learn to ignore alarms); low recall means missed deteriorations (patients die). The ICU usually prefers high recall with acceptable precision. That's why §4.7 suggests "false alarms per patient-day at 80% sensitivity".

### 5.3 Ranking metrics: AUC-ROC and AUPRC

These don't need a threshold. They evaluate how well the model's **scores** rank positives above negatives.

**AUC-ROC.** Plot recall (TPR) against false-positive rate (FPR = FP / (FP+TN)) for every possible threshold. The area under it equals the probability that a random positive window gets a higher score than a random negative window. 0.5 = coin flip, 1.0 = perfect.

**AUPRC (average precision).** Plot precision against recall for every threshold. The area under it is the **average precision**. Crucially, the AUPRC of a random model equals the **positive rate** (prevalence), not 0.5.

**Why AUPRC is the primary metric for imbalanced data.** Take 1,000 positives and 99,000 negatives (1% prevalence). A model with FPR = 5% at recall 80% gives:
- TP = 800, FP = 0.05 × 99,000 = 4,950;
- precision = 800 / 5,750 ≈ **14%**.

On the ROC curve, FPR 5% looks excellent, and the AUC could be about 0.9. On the PR curve, a precision of 14% is immediately visible as "most alarms are false". ROC hides the cost of the huge negative class; PR doesn't.

**How to report AUPRC honestly:** always give the prevalence next to it. "AUPRC 0.30 (prevalence 2.2%)" is a strong result, about 14× random. "AUPRC 0.72 (prevalence ~30%)" is a much weaker claim than it sounds.

> **🔍 Code check:** `summary_report.txt` names "Best AUPRC: Ensemble (0.7248)" but doesn't print the AUPRC of each model in Section 1 ([evaluation.py:278](src/evaluation.py#L278) onward prints only accuracy to AUC). Add AUPRC and prevalence to every row of the report, since it's supposed to be the primary metric.

### 5.4 The figures and what each shows

| Figure (in `results/`) | What it shows | Paper use |
|---|---|---|
| `roc_curves.png` | ROC per model | Standard; keep, but secondary |
| `pr_curves.png` | PR per model, with the prevalence line | **Main figure** for discrimination |
| `confusion_matrices.png` | Counts at threshold 0.5 | Supplementary; redo with validation-chosen thresholds |
| `shap_summary.png` | SHAP values for XGBoost: which features push predictions up or down, per window | Interpretability section; strong reviewer appeal |
| `feature_importance.png` | Tree split importance / LR coefficients | Supplementary (SHAP is better) |
| `lstm_training_history.png` | Train/val loss per epoch | Shows no severe overfitting; supplementary |
| `trajectory_examples.png` | Vitals of sample patients with flags | Nice qualitative figure |

**SHAP in one paragraph.** SHAP (SHapley Additive exPlanations) splits a single prediction into contributions from each feature, based on game theory: how much does adding this feature change the prediction, averaged over all orderings of features? The summary plot shows, for every feature, a dot per window: its position = contribution, its colour = feature value. If you see "high `spo2_min_raw` → negative contribution", the model learned "low SpO2 means danger". Under the current labels, expect SHAP to show `*_min_raw` and `*_max_raw` dominating, which is itself evidence of the label leakage (the model is reading thresholds).

> **🔍 Code check:** `plot_trajectory_examples` is passed `ml_results['LogisticRegression']['metrics']['y_pred']` ([main.py:389](main.py#L389)), which are predictions on the inner ML split, while the dataframe it plots is the full processed set. The predictions probably don't line up with the rows shown. Check this figure before using it.

---

## Part 6: §3.7 Applications

**FastAPI backend** ([backend.py](backend.py)): a REST service. You can create patients, generate simulated readings step by step, and call `/predict`, which loads the saved models (`models/*.pkl`, `models/*.pt`, the scaler and feature names) to score the current window. `/prognosis` and export endpoints sit alongside.

**Streamlit dashboard** ([app.py](app.py)): the UI on top. It's marked final; don't change it.

**Why it matters for the paper:** only as a "system demonstration" paragraph or figure (the architecture diagram in §5.3). Reviewers of a methods paper care about the evaluation, not the app. But an architecture figure showing *data → pipeline → models → API → dashboard* makes the work look complete and deployable.

**Important consequence of §4.1:** when you retrain with new labels, the saved models in `models/` change, and **the 54-feature order in `feature_names.pkl` must stay the same** as what `backend.py` builds at prediction time. If you change features (e.g. drop `roc`), update both.

---

## Part 7: §3.8 The 14 bugs already fixed

These are worth understanding because the paper's Methods section implicitly claims none of them exist. Grouped by type:

**Leakage bugs (the paper would be invalid without these fixes)**

| # | Bug | Why it was wrong |
|---|---|---|
| 5 | Centred smoothing | Used hour *t+1* to smooth hour *t* (see 1.4) |
| 8 | Whole-timeline normalisation | Mean/SD included future deterioration hours (see 1.5) |
| 9 | Window-level split | Same patient in train and test (see 1.1) |

**Modelling bugs (results were meaningless)**

| # | Bug | Why it was wrong |
|---|---|---|
| 10 | LSTM all-negative | No `pos_weight`, so the model collapsed to the majority class (see 3.4) |
| 12 | Symmetric `abs(z)` | Recovery flagged as deterioration (see 4.3) |
| 13 | Unweighted instability | Temperature counted as much as SpO2 |
| 14 | GRU/BiLSTM left out | Trained but not reported, which would be cherry-picking by omission |

**Robustness bugs (crashes or silent NaN)**

| # | Bug | Fix |
|---|---|---|
| 1 | Hard-coded instability threshold | Moved into the constructor so it can be tuned |
| 3 | Divide-by-zero in rate of change and baseline deviation | Masks for zero denominators |
| 4 | Bare `except:` | Specific exceptions, so real errors aren't hidden |
| 6 | Inconsistent data path | Fixed path logic when the CSV is missing |
| 7 | Non-ASCII crashing Windows consoles | ASCII-only prints (that's why some prints show `?`) |
| 11 | GPU out of memory | Per-batch transfer to the GPU |

**Documentation**

| # | Bug | Fix |
|---|---|---|
| 2 | Docstring claimed DTW similarity | It's Euclidean; corrected. Never claim a method in the paper that the code doesn't do. |

---

## Part 8: §3.9 Last recorded results

The table in §3.9 shows the GRU winning (AUC 0.920, F1 0.765), trees around 0.85 AUC, the ensemble below the GRU, and the rule detector at F1 0.31.

**How to read it, given everything above:**

1. **It's a detection task, not prediction** (§4.1). The model sees `spo2_min_raw` in a window whose label is literally "was SpO2 < 94 at the last hour". The numbers measure how well a model reads thresholds after smoothing, not how early it predicts.
2. **Why isn't AUC ~1.0 if the label is visible?** Because of the 3-hour causal smoothing (the raw features are smoothed, but the label was computed on unsmoothed values), the single-hour label versus the 12-hour window aggregates, and imputation. The signal is blurred but still there. That's why AUC is "high but not perfect".
3. **Why does the GRU win?** It sees the 12 hourly raw values individually, including the **last hour**, which is the label hour. Window aggregates (mean/min/max over 12 hours) dilute the last hour. The GRU can focus on it. That's consistent with leakage, not necessarily with better temporal modelling.
4. **Rows aren't measured on the same patients** (see the code check in 1.1): ML on the inner split, DL and ensemble on the held-out test set, the rule detector on all patients.
5. **Prevalence isn't recorded.** Precision of about 0.5 at recall 0.7 suggests a positive rate of roughly 25–35%. The report's note about a "2–3% positive rate" is left over from the SepsisLabel era and is wrong for this run.
6. **README numbers differ** (GRU 0.955, "12,564 patients") and are unexplained, which is why §4.8 asks for a timestamped metrics log.

**Bottom line:** the table proves the pipeline runs end to end. It proves nothing about early prediction. Treat it as a smoke test.

---

## Part 9: §4.1 Label leakage, the critical blocker

### 9.1 The problem in one toy example

Patient X, hours 0–11, window label = label at hour 11:

| Hour | 0 | … | 9 | 10 | 11 |
|---|---|---|---|---|---|
| SBP | 120 | … | 110 | 98 | **88** |
| Label (SBP < 90?) | 0 | … | 0 | 0 | **1** |

The feature `systolic_bp_min_raw` for this window is about 88–95 (smoothed). The rule "if `sbp_min_raw` < ~93 then predict 1" gets this right **without any trajectory reasoning at all**. The model's job has become "copy the threshold rule". That's why:
- the task is answerable by an `if` statement;
- there's no lead time: the "prediction" happens at the same hour as the event;
- "detects 12 hours earlier" and "beats NEWS2" can't be supported (NEWS2 *is* essentially a set of thresholds on current vitals; you'd be comparing thresholds with a model that learned the same thresholds).

**The general rule:** a label must describe something that happens *after* the input window ends, or be defined independently of the inputs.

### 9.2 Option A (recommended): use the real `SepsisLabel`

**What `SepsisLabel` is.** In PhysioNet/CinC 2019, each patient's sepsis onset time *t_sepsis* is defined by the Sepsis-3 criteria: suspected infection (cultures plus antibiotics) together with an acute rise of ≥ 2 in the SOFA organ-failure score. The challenge then sets `SepsisLabel = 1` from **6 hours before** *t_sepsis* onward (and 0 for all non-sepsis patients). So a positive window means "this patient is within 6 hours of meeting sepsis criteria, or has met them". That's inherently an early-prediction target.

**Why it's the strongest choice for an IEEE paper:**
- the label is defined by clinicians' data (cultures, antibiotics, SOFA), **not** by thresholds on the 6 input vitals, so no direct leakage;
- it's the official target of a well-known challenge, so reviewers know it, and you can compare with published results;
- `apply_early_warning_labels()` already exists in [data_adapter.py:209](src/data_adapter.py#L209) if you want a 12-hour horizon variant later.

**What changes in the code:**
1. Remove or skip the call at [main.py:97-98](main.py#L97-L98). The loader already maps `SepsisLabel → label`.
2. Expect about 2% positive hours and about 9% positive patients in training set A. Stratified patient split now really matters.
3. Expect lower AUC (published models on this data typically land around 0.75–0.85 hourly AUROC) and much lower AUPRC (often 0.05–0.15). That's **normal and honest**. Report prevalence next to AUPRC.
4. `pos_weight` will hit the cap of 15 (ratio about 45:1). Decide the cap on validation.
5. **Re-check the bfill-of-labs issue** (1.3). With sepsis as the target, back-filled lactate and WBC become a real leak.
6. Consider stopping each sepsis patient's windows some hours after onset: after onset, the patient is already septic, and "predicting" it is detection again. A common choice is to keep only windows ending before *t_sepsis* plus a small margin, or to evaluate lead time only on pre-onset windows (Part 10).

**One subtlety.** The 6-hour shift means the label turns on *before* clinical onset, but a model can still partly "detect" sepsis that's already physiologically underway. That's fine. The lead-time analysis (Part 10) will measure how early, honestly.

### 9.3 Option B: forecast the threshold labels

Keep the "general deterioration" story, but make it a true forecast:

```
For window covering hours [t−11, t]:
    if any threshold is breached at hour t   →  EXCLUDE the window (already deteriorating)
    elif any threshold is breached in [t+1, t+H]  →  label 1
    else  →  label 0
```

Pseudo-code sketch for a new function in `data_adapter.py`:

```python
def apply_forecast_labels(df, horizon=6):
    df = df.sort_values(['patient_id', 'timestamp']).copy()
    breach = threshold_breach(df)                       # same rules as apply_deterioration_labels
    future = (breach.groupby(df['patient_id'])
                    .transform(lambda s: s[::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1)))
    df['label'] = future.fillna(0).astype(int)          # breach in the next `horizon` hours
    df['exclude'] = breach.astype(bool)                 # already in breach now
    return df
```

and in `create_sliding_windows`, skip windows whose last row has `exclude == True`. (Check the rolling/shift logic carefully on a toy patient before using it. Off-by-one errors here would reintroduce leakage.)

**Pros:** higher positive rate, more training signal, a broader "deterioration" framing.
**Cons:** the label is still defined by the same 6 vitals, so a reviewer may argue that the model is just extrapolating trends of those vitals. That's actually what trajectory modelling *should* do, so it's defensible, but less clean than Option A. It also can't be compared with published benchmarks.

**Recommendation:** Option A for the main results. Option B could be a secondary experiment if time allows.

### 9.4 After the fix

Retrain every model, regenerate every figure, rewrite `README.md`. Old numbers must not appear anywhere.

---

## Part 10: §4.2 Lead-time analysis

**This is the paper's core contribution.** Everything else is supporting evidence.

### 10.1 Definitions

For each **positive patient** *p* with onset time *T_p* (first hour with label 1, or *t_sepsis* for Option A):

- **First alarm time** *A_p*: the first hour at which the model's score crosses the threshold (chosen on validation), looking only at windows ending **before** onset, and usually within some look-back limit (e.g. 48 h before onset) so a random early alarm doesn't count.
- **Lead time** = *T_p − A_p* (hours). Positive means early warning.
- Patients with no alarm before onset are **missed** (lead time undefined, counts as a false negative for detection).

### 10.2 What to report

1. **Median lead time and IQR** (25th–75th percentile) for each model, among detected patients.
2. **Sensitivity vs hours before onset:** for *h* ∈ {1, 2, 4, 6, 8, 12}, the fraction of positive patients who had an alarm at least *h* hours before onset. Plot one line per model. This is the key figure.
3. The **false-alarm rate** at the same threshold (alarms on negative patients per patient-day). Without it, a model could "win" lead time by alarming constantly.

### 10.3 Sketch

```python
def lead_times(scores, patient_ids, hours, onset_hour, threshold, max_lookback=48):
    """scores/patient_ids/hours aligned per window (hour = window's last hour)."""
    out = {}
    for p, T in onset_hour.items():                 # positive patients only
        m = (patient_ids == p) & (hours < T) & (hours >= T - max_lookback)
        alarm_hours = hours[m][scores[m] >= threshold]
        out[p] = (T - alarm_hours.min()) if len(alarm_hours) else None   # None = missed
    return out
```

You'll need each window's **end hour**. Currently `create_sliding_windows` returns only X, y and patient IDs, so add the window's last timestamp or hour index as a fourth return value.

### 10.4 The comparison that is the paper

Run the same analysis for:
- **snapshot thresholds**: alarm when any single current vital crosses a fixed limit (exactly what `apply_deterioration_labels` computes, applied as a *predictor*);
- **NEWS2** (Part 11), alarm at score ≥ 5 or ≥ 7;
- the **rule-based trajectory detector**;
- the **learned models** (XGBoost, GRU, …).

If the trajectory methods show a higher sensitivity curve at 4–8 h before onset **at a comparable false-alarm rate**, that's the claim "detects deterioration hours earlier than snapshot methods", now with evidence.

---

## Part 11: §4.3 NEWS2 clinical baseline

**What NEWS2 is.** The National Early Warning Score 2 (Royal College of Physicians, UK, 2017) is the standard bedside early-warning score. Each vital gets 0–3 points, and the points are summed. It's a **snapshot** method: it uses only current values. That makes it the perfect comparator for a "trajectories beat snapshots" paper.

**Scoring table (SpO2 scale 1):**

| Parameter | 3 | 2 | 1 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|
| Resp. rate (/min) | ≤ 8 | | 9–11 | 12–20 | | 21–24 | ≥ 25 |
| SpO2 (%) | ≤ 91 | 92–93 | 94–95 | ≥ 96 | | | |
| Supplemental O2 | | Yes = 2 | | Air = 0 | | | |
| Systolic BP (mmHg) | ≤ 90 | 91–100 | 101–110 | 111–219 | | | ≥ 220 |
| Pulse (bpm) | ≤ 40 | | 41–50 | 51–90 | 91–110 | 111–130 | ≥ 131 |
| Consciousness | | | | Alert = 0 | | | New confusion/V/P/U = 3 |
| Temperature (°C) | ≤ 35.0 | | 35.1–36.0 | 36.1–38.0 | 38.1–39.0 | ≥ 39.1 | |

**Clinical response bands:** 0–4 low; a 3 in any single parameter means low-medium (urgent review); 5–6 medium; ≥ 7 high.

**What PhysioNet 2019 has:** RR, SpO2, SBP, HR and temperature, yes. **Consciousness: not available**, so document it as omitted (score 0). **Supplemental O2:** PhysioNet has an `FiO2` column (fraction of inspired oxygen; room air is about 0.21), which the loader currently doesn't map ([data_adapter.py:28-44](src/data_adapter.py#L28-L44)). FiO2 > 0.21 is a reasonable proxy for "on oxygen". It's sparse, so forward-fill it and say how you handled missing values.

**How to use it:**
- As a **continuous score**: compute NEWS2 at the window's last hour and use it as a ranking score, so you get AUC/AUPRC directly comparable with the models.
- As an **alarm**: NEWS2 ≥ 5 (or ≥ 7) for the lead-time analysis.

**Implementation note:** write it as one vectorised function on the **raw, un-smoothed** vitals (that's how it's used at the bedside), test it on a few hand-calculated rows, and cite the RCP 2017 document.

---

## Part 12: §4.4 Statistical rigour

### 12.1 Why a single number isn't enough

"GRU AUC 0.920 vs XGBoost 0.853" from one split could flip with a different random seed. Reviewers want to know: how uncertain is each number, and is the difference real?

### 12.2 Bootstrap 95% confidence intervals, at patient level

**Idea:** pretend the test set is the population. Resample it with replacement many times, recompute the metric each time, and use the spread.

**Patient level is essential.** Windows from one patient are highly correlated (they overlap by 11/12). Resampling windows treats them as independent and gives CIs that are too narrow. Resample **patients**, then take all their windows.

```python
rng = np.random.default_rng(42)
pids = np.unique(test_pids)
aucs = []
for _ in range(2000):
    sample = rng.choice(pids, size=len(pids), replace=True)
    idx = np.concatenate([np.where(test_pids == p)[0] for p in sample])
    if y[idx].min() == y[idx].max():      # skip samples with only one class
        continue
    aucs.append(roc_auc_score(y[idx], scores[idx]))
lo, hi = np.percentile(aucs, [2.5, 97.5])
```

(Precompute a dict `pid → indices` to make this fast.) 1,000–2,000 resamples is usually enough for 95% CIs.

### 12.3 Patient-level k-fold cross-validation

Instead of one 70/10/20 split, use 5 folds. Each patient is in the test fold exactly once. Report mean ± SD across folds.

- `GroupKFold(n_splits=5)` with `groups=patient_ids` ensures no patient is in two folds.
- `StratifiedGroupKFold` additionally keeps the positive-patient ratio similar per fold. Prefer it for `SepsisLabel`.
- **Everything** that's fitted (scaler, imputation means, thresholds, `pos_weight` cap decisions) must be fitted inside each fold's training part.
- Inside each training fold, still hold out some patients for DL early stopping.

DL models × 5 folds × 20K patients is expensive. If time is short, do 5-fold for ML models and the rule detector, and bootstrap CIs on the single split for DL. State this in the paper.

### 12.4 Is model A really better than model B?

- **DeLong test:** an analytic test for the difference between two correlated AUCs (same test set). Fast, standard in medical papers. Note that it assumes independent samples, which windows aren't.
- **Paired patient-level bootstrap** (more robust here): in each bootstrap resample, compute AUC_A − AUC_B. If the 95% CI of the difference excludes 0, the difference is significant. This uses the same loop as 12.2 and handles within-patient correlation correctly.

---

## Part 13: §4.5 and §4.6 Ensemble and rule-based detector

### 13.1 Why the current ensemble underperforms

`0.40·RF + 0.35·LR + 0.25·LSTM` ([main.py:317](main.py#L317)):
- the weights were picked by hand, not learned;
- it **leaves out the GRU**, the best model;
- it **includes LR**, the weakest model, with the second-highest weight;
- the models' probabilities are on different scales (each re-weighted differently), so averaging raw probabilities mixes incompatible scores.

Result: worse than the GRU alone. An ensemble that loses to its best member isn't a contribution.

### 13.2 Option 1: stacking

1. Get each base model's predictions on the **validation** patients (models trained on train only).
2. Fit a small logistic regression: `meta_input = [p_GRU, p_XGB, p_LSTM, instability_score, NEWS2]`, target = validation label.
3. Apply to test predictions.

The meta-model learns the weights *and* rescales the scores. Never fit it on test predictions; that's leakage again. The ML models' current train+val merge must change for this: base models must not have seen the validation patients.

### 13.3 Option 2: drop it as a contribution

Report it only in an ablation table ("ensembling didn't help"). This is honest and costs nothing.

### 13.4 The rule detector (§4.6)

F1 0.31 is far below the learned models, but remember it's evaluated unfairly (Part 4 code check). The three options in PROJECT_STATUS.md:
1. **Tune** `instability_threshold`, `persistence_threshold` and the SD multipliers **on validation** (a small grid search), and report test once.
2. **Hybrid:** add `instability_score` (and maybe consecutive-hours-above-threshold) as features for XGBoost/GRU. Then the ablation "XGBoost with vs without trajectory score" directly measures the value of your clinical trajectory logic. **This is probably the strongest framing for the paper**: "clinically designed trajectory features improve learned models by X AUPRC".
3. **Reposition** it as the interpretable baseline and compare it with NEWS2 (both are rule-based; if yours beats NEWS2 on lead time, that's a clean story).

---

## Part 14: §4.7 Nice-to-haves

### 14.1 Calibration

A model is **calibrated** if, among windows given probability 0.3, about 30% are actually positive. Re-weighted models (Part 3) are systematically over-confident on positives.
- **Reliability curve:** bin predictions (e.g. 10 bins), plot mean predicted vs observed fraction. A perfect model sits on the diagonal. `sklearn.calibration.calibration_curve`.
- **Brier score:** mean of (p − y)². Lower is better; it mixes calibration and discrimination.
- **Fixes:** Platt scaling (a logistic fit on the scores) or isotonic regression, **fitted on validation**. `CalibratedClassifierCV` for sklearn models; for DL, fit a 1-D logistic regression on validation logits.

Clinicians care because a calibrated "70% risk" is actionable; an uncalibrated score is just a ranking.

### 14.2 Subgroup analysis

Report AUROC/AUPRC by age band (e.g. <50, 50–65, 65–80, >80) and gender. PhysioNet has `Age` (already loaded) and `Gender` (in the file header, **not** currently mapped in `_PHYSIONET_MAP`, so add it). This checks fairness: does the model work equally well for everyone? Small subgroups will have wide CIs; show them.

### 14.3 Ablation study

Remove one component at a time and measure the drop. Suggested rows:

| Ablation | What it tests |
|---|---|
| Raw features only | Value of z-score trajectory features |
| z-score features only | Value of absolute levels |
| No directional thresholds (symmetric) | Bug #12 fix, as a contribution |
| No clinical weights (equal) | Bug #13 fix, as a contribution |
| No persistence (1 hour) | Value of "sustained" |
| Window 6 / 12 / 24 h | Sensitivity to window length |
| No labs | How much is sepsis-lab signal vs vital trajectories |

Your novel claim lists *adaptive baselines, directional thresholds, clinical weights*. **The ablation is how you prove each one matters.** Without it, they're just design choices.

### 14.4 External validation

PhysioNet 2019 has two hospital systems: set A and set B. Train on A, test on B, without retuning anything. A drop in performance is expected and normal; reporting it honestly is a strength. `load_physionet_2019` already looks for `training_setB/` ([data_adapter.py:85-88](src/data_adapter.py#L85-L88)). You'd need to download it and keep the two sets separate (currently the loader would merge them).

### 14.5 Alarm burden

At a threshold giving 80% sensitivity (chosen on validation), how many alarms per patient-day does each model raise? For example: "GRU 0.8 false alarms per patient-day vs NEWS2 2.1". That's the number an ICU manager understands, and it's the practical answer to alarm fatigue.

---

## Part 15: §4.8 Housekeeping

- **Run on all patients** (about 20K in set A) and log patient count, window count and positive rate per split. These go straight into the cohort-flow diagram.
- **Log every run** to a timestamped JSON/CSV containing the config (label type, window, seed, `pos_weight`, git commit hash) and all metrics. This prevents the README-vs-report mismatch from ever happening again. A 20-line function at the end of `main.py` is enough.
- **RESEARCH_METHODOLOGY.md:** remove the stray `python -m uvicorn` line; update 5-minute resampling → 1 h, the model list, and the date.
- **README.md:** replace the results and claims after the re-run.
- **Code debt (deferred):** `VITAL_COLUMNS` is defined in four classes (if one changes, the others silently disagree); `print` instead of `logging`. Not paper-blocking.

**Add from this deep dive:** the corrections in Part 18 (feature count 54, metrics source, bfill, split-mean fill, the rule detector's evaluation).

---

## Part 16: §5 Paper writing

### 16.1 Structure (IEEE conference, about 6 pages, IEEEtran)

For each section, here's what it must contain, given this project:

1. **Abstract (~200 words):** problem (late detection, alarm fatigue) → method (trajectory features + sequence models + rule-based sustained deviation) → data (PhysioNet 2019, N patients) → headline numbers (**AUPRC with prevalence, median lead time vs NEWS2**) → one-line conclusion.
2. **Introduction:** why snapshot scores (NEWS2, MEWS) miss slow deterioration; why trajectories help; **3 contribution bullets**, e.g.: (i) a leakage-safe trajectory pipeline with adaptive per-patient baselines; (ii) a clinically weighted, directional, sustained-deviation score that improves learned models (ablation); (iii) lead-time analysis showing earlier warning than NEWS2 at matched false-alarm rate.
3. **Related work:** early-warning scores; PhysioNet 2019 challenge entries (Reyna et al., 2020, describes the challenge); RNNs for ICU time series; interpretable trajectory methods.
4. **Methods:** cohort (inclusion/exclusion, e.g. < 12 h stay excluded); labelling (§4.1 choice, exactly); pipeline (Part 1, *including* imputation details); features (all 54); models plus imbalance handling; trajectory detector (Part 4 equations); evaluation protocol (patient-level CV, bootstrap, threshold chosen on validation, lead-time definition).
5. **Results:** main table with 95% CIs (AUROC, AUPRC, F1/sensitivity at the chosen threshold) including NEWS2; PR curves; **lead-time figure**; SHAP; ablation table; subgroups (can be supplementary).
6. **Discussion:** what the lead time means clinically; why trajectory features help; limitations (retrospective, one data source or two hospitals, hourly resolution, no consciousness or O2 data for NEWS2, sepsis-specific label).
7. **Conclusion.**

### 16.2 Figures

**Already have (regenerate after the label fix):** ROC, PR, confusion matrices, SHAP, feature importance, training history, trajectory examples.

**Still needed:**
- **Lead-time / sensitivity-vs-hours curve:** the money figure.
- **Calibration plot.**
- **System architecture diagram:** data → preprocessing → features → models → API → dashboard.
- **Cohort flow diagram:** 20,027 files → after dropping empty rows → after < 12 h exclusion → train/val/test counts.

With a 6-page limit, you'll likely fit: architecture, PR curves, lead-time curve, SHAP, plus 2–3 tables. Others go to supplementary material.

---

## Part 17: §6 Order of work, and why that order

| Step | Task | Why it's in this position |
|---|---|---|
| 1 | Fix labels (§4.1) | Every number and figure depends on the label. Anything done before this is thrown away. |
| 2 | NEWS2 (§4.3) | Cheap (one function), and it's the comparator for step 3. |
| 3 | Lead time (§4.2) | The core claim; needs the new labels and NEWS2. |
| 4 | Bootstrap + 5-fold CV (§4.4) | Turns step 1–3 numbers into publishable numbers. |
| 5 | Stacking / hybrid (§4.5, §4.6) | Improvements; only meaningful once the evaluation is solid. |
| 6 | Final full run + logging (§4.8) | The run whose numbers go into the paper. Logging must exist *before* this run. |
| 7 | Calibration, subgroups, ablation, external (§4.7) | Strengthens the paper; ablation is close to essential for the novelty claim. |
| 8 | Write the paper (§5) | Methods can be drafted in parallel from step 1, results only after step 6. |
| 9 | Update README / methodology (§4.8) | Last, so it reflects final numbers. |

**Suggested additions to step 1**, from the code checks in this document: make all rows of the results table use the same held-out test patients; stop back-filling labs; fill with training-set statistics; evaluate the rule detector on test windows; add window end-hour to the window builder (needed in step 3 anyway).

---

## Part 18: Summary of code findings

Things found by reading the code that PROJECT_STATUS.md doesn't mention or states differently. Consider adding them to PROJECT_STATUS.md.

| # | Finding | Where | Severity |
|---|---|---|---|
| 1 | ML rows in `summary_report.txt` use the inner split (`'metrics'`), not the held-out test set (`'test_metrics'`); DL rows use held-out test | [evaluation.py:278](src/evaluation.py#L278), [main.py:177-181](main.py#L177-L181) | 🔴 Results table isn't like-for-like |
| 2 | Feature vector is 54-D, not 38-D (labs, measurement frequency, age) | [feature_engineering.py:250-277](src/feature_engineering.py#L250-L277) | 🟠 Doc/paper accuracy |
| 3 | Back-fill uses future values, notably labs copied back up to many hours | [preprocessing.py:60](src/preprocessing.py#L60), [:77](src/preprocessing.py#L77), [data_adapter.py:156](src/data_adapter.py#L156) | 🟠 Look-ahead; matters more with SepsisLabel |
| 4 | Final fill uses the split-wide mean (test mean on test), not patient mean or training mean | [preprocessing.py:226](src/preprocessing.py#L226) | 🟡 Small statistic leak |
| 5 | Rule detector evaluated on all patients, per row, on double-z-scored values | [main.py:288](main.py#L288), [trajectory_logic.py:307](src/trajectory_logic.py#L307) | 🟠 Unfair comparison |
| 6 | Windows ending before hour 12 use a baseline that includes later hours | [preprocessing.py:163](src/preprocessing.py#L163) | 🟡 Minor look-ahead |
| 7 | `pos_weight` capped at 15 for DL models | [dl_models.py:103-106](src/dl_models.py#L103-L106) | 🟡 Must be reported |
| 8 | All models use a fixed 0.5 threshold despite re-weighting | [dl_models.py:296](src/dl_models.py#L296), sklearn `predict()` | 🟡 Choose on validation |
| 9 | Summary report doesn't print per-model AUPRC or prevalence, and the "2–3% positive" note is stale | [evaluation.py:254-301](src/evaluation.py#L254-L301) | 🟡 Reporting |
| 10 | `trajectory_examples.png` overlays inner-split LR predictions on the full dataset | [main.py:387-392](main.py#L387-L392) | 🟡 Check figure |
| 11 | DL models don't receive labs or age; ML models do | [feature_engineering.py:330-332](src/feature_engineering.py#L330-L332) | 🟡 State in paper |
| 12 | Comment "normalization stats computed only on training patients" is inaccurate (per-patient stats are computed for every split, which is correct) | [main.py:101-102](main.py#L101-L102) | 🟡 Wording |
| 13 | `Gender` and `FiO2` exist in PhysioNet but aren't loaded (needed for subgroups and NEWS2) | [data_adapter.py:28-44](src/data_adapter.py#L28-L44) | 🟡 Needed for §4.3, §4.7 |

---

## Glossary

| Term | Meaning |
|---|---|
| **AUC-ROC** | Area under the ROC curve; probability a random positive outranks a random negative |
| **AUPRC** | Area under the precision–recall curve (average precision); baseline = prevalence |
| **Back fill (bfill)** | Fill a missing value with the *next* known value; uses the future |
| **BCE** | Binary cross-entropy, the standard loss for yes/no problems |
| **BCEWithLogitsLoss** | PyTorch loss combining sigmoid + BCE stably; takes raw logits |
| **Bootstrap** | Resample with replacement to estimate uncertainty |
| **Calibration** | Whether predicted probabilities match observed frequencies |
| **Causal** | Using only past and present information |
| **class_weight='balanced'** | sklearn option weighting each class by n / (k · n_c) |
| **DeLong test** | Statistical test comparing two correlated AUCs |
| **Early stopping** | Stop training when validation loss stops improving |
| **FiO2** | Fraction of inspired oxygen; > 0.21 means supplemental O2 |
| **Forward fill (ffill)** | Fill a missing value with the last known value; causal |
| **GroupKFold** | Cross-validation where groups (patients) never span folds |
| **Label leakage** | Inputs contain the information that defines the label |
| **Lead time** | Hours between the first alarm and onset |
| **Logit** | Raw model output before sigmoid; any real number |
| **NEWS2** | National Early Warning Score 2, a UK snapshot bedside score |
| **Persistence threshold** | Consecutive abnormal hours required before flagging |
| **pos_weight** | Multiplier on the positive-class loss term in BCEWithLogitsLoss |
| **Prevalence** | Fraction of positives in a dataset |
| **scale_pos_weight** | XGBoost/LightGBM multiplier on positive-sample gradients |
| **SepsisLabel** | PhysioNet 2019 label: 1 from 6 h before Sepsis-3 onset |
| **SHAP** | Shapley-value explanation of each feature's contribution |
| **SOFA** | Sequential Organ Failure Assessment score; part of Sepsis-3 |
| **Stacking** | Training a meta-model on base models' validation predictions |
| **Stratification** | Keeping class ratios similar across splits |
| **Stride** | Step between consecutive windows (here 1 hour) |
| **z-score** | (value − mean) / SD; here per patient from the first 12 h |

---

## Self-check questions

Try answering these without looking back. If you can, you understand §3.2 onward.

1. Why must the patient-level split happen *before* normalisation and imputation, and which statistic in this pipeline is genuinely cross-patient?
2. Give a numeric example where centred smoothing leaks a future event into the present.
3. Forward fill is causal and back fill isn't. In this pipeline, which data type suffers most from back fill, and why does it matter more with `SepsisLabel`?
4. Why does the z-score use the first 12 hours rather than the whole stay? What's still slightly leaky about it?
5. Why are slopes computed on z-scores but min/max on raw values?
6. With 90,000 negatives and 10,000 positives, what are the `class_weight='balanced'` weights, the `scale_pos_weight`, and the uncapped `pos_weight`? What is the capped `pos_weight` if the ratio is 45:1?
7. Why is `BCEWithLogitsLoss` preferred over applying `sigmoid` and then `BCELoss`?
8. In the rule detector, can a fully abnormal heart rate *alone* trigger a flag? Show the arithmetic.
9. A model has AUPRC 0.30 at 2% prevalence; another has AUPRC 0.70 at 35% prevalence. Which is more impressive relative to random?
10. Explain, using a 12-hour window and the SBP < 90 rule, exactly why the current labels leak.
11. Why is `SepsisLabel` not leaky in the same way, even though sepsis affects vitals?
12. Why must bootstrap CIs resample patients rather than windows?
13. What does a stacked ensemble need that the current train+val merge for ML models prevents?
14. Which three ablation rows directly test the three parts of the novel claim?

# Project Status — ICU Trajectory Deterioration Detection System

**Last reviewed:** 2026-10-28
**Goal:** Publish an IEEE paper on early detection of ICU patient deterioration from vital-sign trajectories.
**Overall state:** The pipeline is built and runs end to end, but the paper **cannot be written yet**. A label-leakage problem invalidates the current results, and the experiments behind the paper's main claim were never implemented.

---

## 1. Project in one paragraph

The system takes hourly ICU vital signs (heart rate, systolic/diastolic BP, SpO2, respiratory rate, temperature) and decides whether a patient is deteriorating. It does this by looking at the **trajectory** over a 12-hour window (trends, volatility, deviation from the patient's own baseline) instead of a single reading. Three families of detectors are compared:

1. **Rule-based trajectory logic.** Patient-specific baselines plus sustained-deviation rules. Interpretable.
2. **Classical ML on engineered window features.** Logistic Regression, Random Forest, XGBoost, LightGBM.
3. **Deep sequence models on raw windows.** LSTM, GRU, BiLSTM, Transformer.

A weighted ensemble, a FastAPI backend and a Streamlit dashboard sit on top.

**Intended novel claim for the paper:** a sustained-deviation trajectory model, using adaptive per-patient baselines, directional vital thresholds and clinically weighted multi-vital instability scoring, detects deterioration *hours earlier* than snapshot (single-reading) methods. The **lead-time** result is meant to be the core contribution.

---

## 2. Repository map

| Path | Lines | Purpose |
|---|---|---|
| `main.py` | 457 | Full pipeline orchestrator (load → split → preprocess → features → train all models → evaluate → report) |
| `src/data_adapter.py` | 383 | PhysioNet 2019 loader, static CSV loader, deterioration-label function, patient-level split |
| `src/data_loader.py` | 216 | `ICUDataLoader`, synthetic ICU data generator (fallback when no real data) |
| `src/preprocessing.py` | 268 | `ICUPreprocessor`: resample, fill gaps, causal smoothing, per-patient z-score |
| `src/feature_engineering.py` | 353 | `TrajectoryFeatureEngineer`: 38-D window features for ML, sequences for DL |
| `src/ml_models.py` | 314 | `MLBaselines`: LR, RF, XGBoost, LightGBM + AUC/AUPRC evaluation |
| `src/dl_models.py` | 1056 | LSTM, GRU, BiLSTM, Transformer models + trainers |
| `src/trajectory_logic.py` | 329 | `TrajectoryBasedDetector`: rule-based sustained-deviation detector |
| `src/evaluation.py` | 389 | ROC/PR curves, confusion matrices, SHAP, feature importance, text report |
| `backend.py` | 589 | FastAPI service: patients, simulated readings, `/predict`, `/prognosis`, export |
| `app.py` | 1666 | Streamlit dashboard (**UI is final, do not change**) |
| `download_physionet.py` | — | Downloads PhysioNet 2019 patient files |
| `save_models.py`, `quick_start.py`, `validate.py`, `tests.py` | — | Utilities and tests |
| `models/` | — | Saved models from the 2026-04-02 run (`*.pt`, `*.pkl`, scaler, feature names) |
| `results/` | — | Figures and `summary_report.txt` from the 2026-04-02 run |
| `RESEARCH_METHODOLOGY.md` | — | Older methodology write-up (partly outdated, see §5.4) |

**Run commands**
```bash
python main.py                                      # full pipeline
streamlit run app.py                                # dashboard
python -m uvicorn backend:app --reload --port 8000  # API backend
python download_physionet.py --n 2000               # fetch more patients
```
Install packages with `"C:\Users\Mukund\Medical Trajectory\.venv\Scripts\python.exe" -m pip install <pkg>`.

---

## 3. What has already been done (in detail)

### 3.1 Data

- **Primary dataset: PhysioNet / Computing in Cardiology Challenge 2019 (sepsis early prediction).** `data/raw/training_setA/` now holds about 20,000 patient `.psv` files, with hourly vitals over the full ICU stay. Loaded by `load_physionet_2019()` in `src/data_adapter.py`, which maps PhysioNet columns to the codebase's names (`HR → heart_rate`, `SepsisLabel → label`, etc.).
- **Secondary dataset:** `data/raw/human_vital_signs_dataset_2024.csv` (200,020 rows, 17 columns). On analysis it is **cross-sectional**: one row per patient, synthetic timestamps, a balanced "High/Low Risk" label. It can't be used for trajectory modelling. Its only valid use is as a "snapshot-only" baseline (`load_human_vitals_static()`).
- **Synthetic fallback:** `generate_synthetic_icu_data()` produces 5-minute synthetic data if PhysioNet files are absent. `main.py` auto-detects which source is available.

### 3.2 Leakage-safe data pipeline (Learn) 

- **Patient-level split before any preprocessing** (`patient_level_split()`, 70/10/20 train/val/test). No patient's windows appear in more than one split, and normalisation stats are not computed on test patients.
- **Resampling** is auto-detected: 1 h for PhysioNet (its native rate), 5 min for synthetic data.
- **Gap filling:** forward fill, then back fill, then patient mean.
- **Causal smoothing:** rolling mean with `center=False`, so no future values leak into the present.
- **Per-patient z-score normalisation using only a baseline window** (the first N records), not the whole stay, which would also leak future information.

### 3.3 Feature engineering (`TrajectoryFeatureEngineer`) (Learn)

- Sliding windows of **12 hours** (`window_size=12`) with stride 1.
- **38-D feature vector per window.** For each of the 6 vitals:
  - trend slope, volatility and rate of change, computed on z-scored values (trajectory shape)
  - mean, min and max, computed on **raw** values, so absolute severity is kept (HR 70 vs 130)
- Plus HR–BP correlation and baseline-deviation features.
- Sequence tensors of shape (window × vitals) for the DL models.
- Robustness fixes: zero-denominator guards, masked zero baselines, specific exception handling, progress logging.

### 3.4 Models

| Model | Configuration | Class-imbalance handling |
|---|---|---|
| Logistic Regression | sklearn default | `class_weight='balanced'` |
| Random Forest | 200 trees, max_depth 10 | `class_weight='balanced'` |
| XGBoost | 300 estimators | `scale_pos_weight = neg/pos` |
| LightGBM | gradient boosting | `scale_pos_weight` |
| LSTM | hidden 128, 2 layers, dropout 0.3, lr 5e-4, ≤100 epochs, batch 256, early-stopping patience 15 | `BCEWithLogitsLoss(pos_weight=neg/pos)` |
| GRU | same as LSTM | same |
| BiLSTM | same as LSTM | same |
| Transformer | implemented and trained, but not in the final comparison | same |
| Ensemble | fixed weights: 0.40·RF + 0.35·LR + 0.25·LSTM, threshold 0.5 | — |

DL training moves data to the GPU per batch instead of loading the whole dataset at once (avoids running out of memory).

### 3.5 Rule-based trajectory detector (`TrajectoryBasedDetector`)

- A patient-specific baseline (mean, SD) from the first 12 records.
- **Directional abnormality:** SpO2 and BP are flagged only when they *drop*; HR and RR only when they *rise*; temperature in both directions.
- **Clinically weighted instability score:** SpO2 3.0, SBP 2.5, DBP 2.0, RR 2.0, HR 1.5, Temp 1.0.
- **Sustained deviation:** deterioration is flagged only when the instability score is above 0.3 for at least 2 consecutive windows (`persistence_threshold`).

### 3.6 Evaluation and figures

Metrics: accuracy, precision, recall, F1, AUC-ROC, **AUPRC** (the right primary metric for imbalanced data). Figures in `results/`: ROC curves, PR curves, confusion matrices, SHAP summary, feature importance, LSTM training history and trajectory examples.

### 3.7 Applications

- **FastAPI backend** (`backend.py`): create, list and delete patients, simulate vital readings step by step, `/predict` with the saved ML and LSTM models, `/prognosis`, and data export.
- **Streamlit dashboard** (`app.py`): the UI layer, considered final.

### 3.8 Bugs already fixed (do not re-fix)

1. Hard-coded instability threshold moved into the constructor.
2. Docstring wrongly claimed DTW similarity (it is Euclidean).
3. Divide-by-zero in rate-of-change and baseline deviation.
4. Bare `except` clauses.
5. Centred smoothing (look-ahead bias) changed to causal.
6. Inconsistent data path when the CSV was missing.
7. Non-ASCII characters crashing Windows cp1252 consoles.
8. Normalisation over the full timeline (look-ahead) restricted to the baseline window.
9. Window-level split (data leakage) replaced by patient-level split.
10. LSTM predicting all-negative (no `pos_weight`).
11. GPU out-of-memory from loading the full dataset.
12. Symmetric `abs(z)` abnormality replaced by directional thresholds.
13. Unweighted instability mean replaced by clinical weights.
14. GRU and BiLSTM were trained but left out of the results.

### 3.9 Last recorded results (2026-04-02, `results/summary_report.txt`)

| Model | AUC-ROC | F1 | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.777 | 0.576 | 0.490 | 0.698 |
| Random Forest | 0.838 | 0.636 | 0.554 | 0.747 |
| XGBoost | 0.853 | 0.649 | 0.561 | 0.770 |
| LightGBM | 0.852 | 0.648 | 0.557 | 0.773 |
| LSTM | 0.879 | 0.706 | 0.663 | 0.754 |
| **GRU** | **0.920** | **0.765** | 0.769 | 0.761 |
| Ensemble | 0.860 | 0.667 | 0.599 | 0.753 |
| Trajectory logic (rule-based) | — | 0.307 | 0.335 | 0.283 |

> ⚠️ These numbers are **not publishable as they stand**. See §4.1.
> ⚠️ `README.md` reports different numbers (GRU AUC 0.955, LSTM 0.922, "12,564 patients"). These don't match `summary_report.txt`, and nothing records which run produced them.

---

## 4. What must be done before writing the paper

### 4.1 🔴 CRITICAL: fix label leakage (blocks everything else)

**Problem.** `main.py` (lines 94–98) replaces PhysioNet's `SepsisLabel` with `apply_deterioration_labels()` (`src/data_adapter.py:264`). That function labels an hour as positive when a vital crosses a fixed threshold **at that same hour** (HR < 40 or > 120, SBP < 90, SpO2 < 94, RR > 24 or < 8, Temp > 38.5 or < 35.5). The window label is then taken from the **last hour inside the window** (`src/feature_engineering.py:180`).

So the model sees the very values that define its label. The task becomes "is a vital above a threshold right now?", which a simple `if` statement solves. It's detection of the present, not early prediction, so there's no lead time to measure. Any IEEE reviewer would flag this as label leakage, and claims like "detects up to 12 hours earlier" or "beats NEWS2" are unsupported as things stand.

**Fix: choose one.**
- **Option A (recommended): use the real `SepsisLabel`.** PhysioNet already sets it 6 h before clinical sepsis onset, so it's a true early-prediction target, and results are directly comparable with the many published papers on this dataset. Expect a positive rate of about 2–5% windows and lower but honest AUC/AUPRC.
- **Option B: forecast the vital-threshold labels.** A window covering hours t-11 to t is labelled 1 if a threshold breach happens in hours t+1 to t+H (H = 6 h, for example), and windows already in breach at time t are excluded. This keeps the "general deterioration" framing.

**Afterwards:** retrain every model, regenerate every figure, and update `README.md`.

### 4.2 🔴 Lead-time analysis (the core novel contribution, not implemented)

- For each true-positive patient, record the hours between the first alarm and onset (sepsis onset, or the first threshold breach under option B).
- Report median and IQR of lead time for each model, and plot sensitivity against hours-before-onset (for example at 1, 2, 4, 6, 8 and 12 h).
- Compare the trajectory model with snapshot methods (single-reading thresholds, NEWS2). This comparison *is* the paper's claim.

### 4.3 🔴 NEWS2 clinical baseline (not implemented)

Compute the National Early Warning Score 2 from the available vitals: RR, SpO2, SBP, HR, temperature, and consciousness or supplemental O2 if available, otherwise documented as omitted. Use it as the standard clinical comparator in the results table.

### 4.4 🔴 Statistical rigour (not implemented)

- **Bootstrap 95% confidence intervals** (for example 1,000–10,000 resamples, at patient level) for AUC, AUPRC, F1 and recall.
- **Patient-level k-fold cross-validation** (5-fold `GroupKFold`/`StratifiedGroupKFold`), reported as mean ± SD. A single 70/10/20 split is weak evidence.
- Optional: DeLong test or paired bootstrap for "GRU vs XGBoost" significance.

### 4.5 🟠 Fix or reframe the ensemble

The current ensemble (fixed 0.40 RF + 0.35 LR + 0.25 LSTM) scores **below the GRU alone**, and leaves the GRU out. Either:
- tune the weights on the validation set or use stacking (logistic regression on validation predictions) and include the GRU, XGBoost and trajectory score, or
- drop the ensemble as a contribution and present it only as an ablation.

### 4.6 🟠 Improve or reposition the rule-based trajectory detector

At F1 0.31 it is far below every learned model. Options:
- tune `instability_threshold`, `persistence_threshold` and the SD multipliers on validation data;
- use its instability score as an extra **feature** for XGBoost or GRU (a hybrid), and show the gain through an ablation;
- present it honestly as the interpretable baseline, not the best performer.

### 4.7 🟡 Nice to have (strengthens the paper)

- **Calibration:** reliability curves and Brier score; Platt or isotonic scaling for the DL outputs.
- **Subgroup analysis:** performance by age band and gender (PhysioNet provides both).
- **Ablation study:** raw-only vs z-score-only vs combined features; with and without directional thresholds; with and without clinical weights; window length 6, 12 and 24 h.
- **External validation:** train on `training_setA`, test on `training_setB` (a different hospital). This is a strong point for reviewers.
- **Alarm burden:** false alarms per patient-day at a fixed sensitivity (for example 80%).

### 4.8 🟡 Housekeeping

- Run the final experiments on **all** available patients (about 20K in `training_setA`) and log the exact patient and window counts plus the positive rate.
- Save the metrics of every run to a JSON/CSV file with a timestamp and config, so the paper's numbers can be traced.
- `RESEARCH_METHODOLOGY.md`: remove the stray uncommitted line (`python -m uvicorn ...`) and update the sections that still describe 5-minute resampling, LR+RF+LSTM only, and the "February 2025" version date.
- `README.md`: replace its results table and claims ("12 hours before", "exceeds NEWS2") with the corrected results.
- Minor code debt (deferred): `VITAL_COLUMNS` is duplicated across 4 classes; `print()` is used instead of `logging`.

---

## 5. Paper writing (after §4)

### 5.1 Suggested structure (IEEE conference, 6 pages, IEEEtran LaTeX)

1. **Abstract:** problem, method, dataset, headline AUPRC and lead time.
2. **Introduction:** alarm fatigue, the limits of snapshot thresholds and NEWS2, and the contributions as 3 bullets.
3. **Related work:** early-warning scores (NEWS2, MEWS); PhysioNet 2019 challenge entries; LSTM/GRU for ICU time series; interpretable trajectory methods.
4. **Methods:** data and cohort, labelling (§4.1), leakage-safe pipeline, features, models, trajectory detector, evaluation protocol.
5. **Results:** main comparison table with 95% CIs, ROC/PR curves, lead-time figure, SHAP, ablations, subgroups.
6. **Discussion:** clinical meaning, interpretability, limitations (single dataset, retrospective, hourly resolution).
7. **Conclusion.**

### 5.2 Figures already available (they must be regenerated after the label fix)
ROC curves, PR curves, confusion matrices, SHAP summary, feature importance, training history, trajectory examples.

### 5.3 Figures still needed
Lead-time and sensitivity curve, calibration plot, system architecture diagram, cohort flow diagram (patients included and excluded).

---

## 6. Recommended order of work

| Step | Task | Section | Priority |
|---|---|---|---|
| 1 | Switch to `SepsisLabel` (or the forecasting labels) and re-run | 4.1 | 🔴 |
| 2 | Add NEWS2 baseline | 4.3 | 🔴 |
| 3 | Add lead-time analysis | 4.2 | 🔴 |
| 4 | Add bootstrap CIs + 5-fold patient CV | 4.4 | 🔴 |
| 5 | Stacked ensemble / trajectory-score hybrid | 4.5, 4.6 | 🟠 |
| 6 | Final run on all patients, log the metrics | 4.8 | 🟠 |
| 7 | Calibration, subgroups, ablations, external validation | 4.7 | 🟡 |
| 8 | Write the paper in IEEEtran | 5 | — |
| 9 | Update README / RESEARCH_METHODOLOGY to match | 4.8 | 🟡 |

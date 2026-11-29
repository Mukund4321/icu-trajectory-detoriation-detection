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

class_balance
BCEWithLogitsLoss
scale_pos_weight 


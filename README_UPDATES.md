# Code Updates & Modality-Ablation Guide (`LSTM_classification`)

This note documents the updates made to `LSTM_classification` to run **EEG-removal and physiological-modality ablation experiments** on your preprocessed dataset (`train.npz`, `val.npz`, `test.npz`, `scaler.json`, `dataset_summary.json`).

---

## Summary of Updates

### 1. Added & Upgraded `ablation_experiment.py` ([ablation_experiment.py](ablation_experiment.py))
- **Direct `.npz` + JSON Loading**: Automatically detects feature/label keys in `train.npz`, `val.npz`, and `test.npz`, and maps all 210 features from `scaler.json` to the 8 modality groups in `dataset_summary.json`:
  - Brain / EEG: `EEG` (65), `EEG_POWER` (52), `EMOTIV_METRICS` (16)
  - Peripheral Physiological: `BVP_PPG` (13), `GSR` (8), `HR` (8), `IBI` (8)
  - Behavioral (Camera): `BEHAVIOR` (40)
- **Cross-Subject Regularization (fixes subject memorization)**:
  - **Balanced class weights** in `CrossEntropyLoss` (and `class_weight="balanced"` in sklearn) so `low`, `high`, and `medium` are weighted equally.
  - **Gaussian input noise** (`--input_noise 0.05`), **higher dropout** (`0.45`), **stronger weight decay** (`1e-2`), **label smoothing** (`0.05`), **attention pooling** over modality LSTM tokens, and **early stopping** (`--patience 5`).
- **Three Model Families (`--models`)**:
  - `lstm_nn`: Regularized Per-Modality Encoder + Attention-Pooled LSTM Late Fusion (PyTorch, CUDA-enabled)
  - `logreg`: L2-Regularized Balanced Logistic Regression (`C=0.05`)
  - `hgb`: Regularized `HistGradientBoostingClassifier` (shallow depth-4 trees with L2 regularization)
- **Six Ablation Presets (`--presets`)**:
  - `all`: All 8 modalities (210 features)
  - `no_eeg`: `BVP_PPG`, `GSR`, `HR`, `IBI`, `BEHAVIOR` (77 features)
  - `physio_only`: `BVP_PPG`, `GSR`, `HR`, `IBI` (37 features — E4 wristband only)
  - `minimal_physio`: `GSR`, `BVP_PPG` (21 features)
  - `behavior_only`: `BEHAVIOR` (40 features — camera only)
  - `eeg_only`: `EEG`, `EEG_POWER`, `EMOTIV_METRICS` (133 features — EEG only)
- **Outputs**: Prints per-class F1 and confusion matrices, and exports `ablation_results.csv` + `ablation_results.json`.

### 2. Original Supplementary Files Preserved
- All original files (`main-5.py`, `models-late.py`, `dataset.py`, `train.py`, `test.py`, etc.) were left untouched for reference.

---

## How to Run

From inside `LSTM_classification`:

### 1. Run all 3 models across all 6 modality presets
```bash
python ablation_experiment.py --data_dir "C:\Users\Tanvir Singh\OneDrive\Desktop\5th SEM\ilgc\30 sep tests"
```

### 2. Run faster (skip `lstm_nn` or pick specific presets)
```bash
python ablation_experiment.py --data_dir "C:\Users\Tanvir Singh\OneDrive\Desktop\5th SEM\ilgc\30 sep tests" --models logreg hgb --presets all no_eeg physio_only eeg_only
```

### 3. Run a custom modality combination
```bash
python ablation_experiment.py --data_dir "C:\Users\Tanvir Singh\OneDrive\Desktop\5th SEM\ilgc\30 sep tests" --modalities GSR HR
```

### 4. Quick synthetic smoke test (no dataset required)
```bash
python ablation_experiment.py --smoke_test
```

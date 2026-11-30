"""
Modality-ablation training and evaluation suite for the 30 sep tests MOCAS dataset.

Compares cross-subject workload classification (low / high / medium) across
sensor-modality subsets (with EEG, without EEG, peripheral physiological only,
minimal physiological, behavioral only, and EEG only) using:
  1. lstm_nn : Regularized Per-Modality Encoder + Attention-Pooled LSTM Late Fusion
  2. logreg  : L2-Regularized Balanced Logistic Regression
  3. hgb     : Regularized HistGradientBoostingClassifier (shallow trees)
"""

import argparse
import csv
import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_DATA_DIR = r"C:\Users\Tanvir Singh\OneDrive\Desktop\5th SEM\ilgc\30 sep tests"

# Ordered modality presets for ablation studies
ABLATION_PRESETS: Dict[str, List[str]] = {
    "all": [
        "EEG",
        "EEG_POWER",
        "EMOTIV_METRICS",
        "BVP_PPG",
        "GSR",
        "HR",
        "IBI",
        "BEHAVIOR",
    ],
    "no_eeg": [
        "BVP_PPG",
        "GSR",
        "HR",
        "IBI",
        "BEHAVIOR",
    ],
    "physio_only": [
        "BVP_PPG",
        "GSR",
        "HR",
        "IBI",
    ],
    "minimal_physio": [
        "GSR",
        "BVP_PPG",
    ],
    "behavior_only": [
        "BEHAVIOR",
    ],
    "eeg_only": [
        "EEG",
        "EEG_POWER",
        "EMOTIV_METRICS",
    ],
}


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_modality_feature_indices(
    summary_path: str, scaler_path: str
) -> Tuple[Dict[str, List[int]], List[str]]:
    """Map each modality group in dataset_summary.json to feature indices in scaler.json."""
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)

    feature_names: List[str] = scaler["feature_names"]
    modalities_cfg: Dict[str, List[str]] = summary["modalities"]
    target_classes: List[str] = summary.get("target_classes", ["low", "high", "medium"])

    modality_indices: Dict[str, List[int]] = {mod: [] for mod in modalities_cfg}
    assigned = set()

    for idx, feat_name in enumerate(feature_names):
        matched_mod = None
        for mod, prefixes in modalities_cfg.items():
            for prefix in sorted(prefixes, key=len, reverse=True):
                if feat_name.startswith(prefix + "_") or feat_name == prefix:
                    matched_mod = mod
                    break
            if matched_mod is not None:
                break
        if matched_mod is not None:
            modality_indices[matched_mod].append(idx)
            assigned.add(idx)

    unassigned = [feature_names[i] for i in range(len(feature_names)) if i not in assigned]
    if unassigned:
        print(f"[WARN] {len(unassigned)} features were not matched to a modality: {unassigned[:5]}")

    return modality_indices, target_classes


def _extract_xy_from_npz(npz_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load feature array X and label array y from an .npz file regardless of key naming."""
    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())

    x_candidates = ["X", "x", "features", "data", "X_train", "X_val", "X_test", "inputs"]
    y_candidates = ["y", "Y", "labels", "label", "target", "targets", "y_train", "y_val", "y_test"]

    x_key = next((k for k in x_candidates if k in keys), None)
    y_key = next((k for k in y_candidates if k in keys), None)

    if x_key is None or y_key is None:
        arrays = {k: data[k] for k in keys}
        if x_key is None:
            x_key = max(arrays.keys(), key=lambda k: arrays[k].ndim * 1000 + arrays[k].size)
        if y_key is None:
            remaining = [k for k in arrays.keys() if k != x_key]
            if not remaining:
                raise KeyError(f"Could not find both feature and label arrays in {npz_path}. Keys: {keys}")
            y_key = remaining[0]

    X = np.asarray(data[x_key], dtype=np.float32)
    y_raw = np.asarray(data[y_key])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y_raw


def encode_labels(
    y_train_raw: np.ndarray,
    y_val_raw: np.ndarray,
    y_test_raw: np.ndarray,
    target_classes: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Convert string, one-hot, or integer labels into 0..C-1 int64 arrays."""
    def _to_1d(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2 and arr.shape[1] > 1:
            return np.argmax(arr, axis=1)
        return arr.reshape(-1)

    y_tr = _to_1d(y_train_raw)
    y_va = _to_1d(y_val_raw)
    y_te = _to_1d(y_test_raw)

    if y_tr.dtype.kind in ("U", "S", "O"):
        label_to_idx = {str(lbl): i for i, lbl in enumerate(target_classes)}
        for val in np.unique(np.concatenate([y_tr, y_va, y_te])):
            s = str(val)
            if s not in label_to_idx:
                label_to_idx[s] = len(label_to_idx)
                target_classes.append(s)
        y_tr = np.array([label_to_idx[str(v)] for v in y_tr], dtype=np.int64)
        y_va = np.array([label_to_idx[str(v)] for v in y_va], dtype=np.int64)
        y_te = np.array([label_to_idx[str(v)] for v in y_te], dtype=np.int64)
    else:
        y_tr = y_tr.astype(np.int64)
        y_va = y_va.astype(np.int64)
        y_te = y_te.astype(np.int64)

    return y_tr, y_va, y_te, target_classes


class ModalityLateFusionNet(nn.Module):
    """
    Regularized per-modality encoder + attention-pooled LSTM late-fusion classifier.

    Designed for cross-subject generalization: uses Gaussian input noise during
    training, LayerNorm, high dropout, and attention pooling over modality tokens
    to avoid memorizing training-subject baselines.
    """

    def __init__(
        self,
        modality_dims: Sequence[int],
        num_classes: int,
        embed_dim: int = 24,
        lstm_hidden: int = 48,
        dropout: float = 0.45,
        input_noise: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_noise = input_noise
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, embed_dim),
                    nn.LayerNorm(embed_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for dim in modality_dims
            ]
        )
        self.fusion_lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.attn_pool = nn.Linear(lstm_hidden, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(lstm_hidden // 2, num_classes),
        )

    def forward(self, modality_tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        encoded_tokens = []
        for enc, x in zip(self.encoders, modality_tensors):
            if self.training and self.input_noise > 0:
                x = x + self.input_noise * torch.randn_like(x)
            h = enc(x).mean(dim=1) if x.dim() == 3 else enc(x)
            encoded_tokens.append(h)

        seq = torch.stack(encoded_tokens, dim=1)  # (B, M, embed_dim)
        lstm_out, _ = self.fusion_lstm(seq)       # (B, M, lstm_hidden)
        attn_weights = torch.softmax(self.attn_pool(lstm_out), dim=1)
        fused = (lstm_out * attn_weights).sum(dim=1)
        return self.classifier(fused)


def slice_modalities(
    X: np.ndarray, modality_indices: Dict[str, List[int]], selected_modalities: List[str]
) -> List[torch.Tensor]:
    """Slice feature array X into a list of tensors, one per selected modality."""
    return [torch.from_numpy(X[..., modality_indices[mod]]) for mod in selected_modalities]


def get_flat_feature_matrix(
    X: np.ndarray, modality_indices: Dict[str, List[int]], selected_modalities: List[str]
) -> np.ndarray:
    """Return a 2D (N, D_selected) numpy matrix for tabular ML models."""
    cols = [idx for mod in selected_modalities for idx in modality_indices[mod]]
    sub = X[..., cols]
    if sub.ndim == 3:
        sub = sub.mean(axis=1)
    return sub


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Compute accuracy, macro-F1, weighted-F1, per-class F1, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class_f1": [round(float(v), 4) for v in per_class_f1],
        "cm": cm,
    }


def evaluate_torch_model(
    model: nn.Module, loader: DataLoader, num_modalities: int, device: torch.device
) -> Dict[str, object]:
    """Evaluate a PyTorch model on a DataLoader."""
    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            mod_inputs = [t.to(device) for t in batch[:num_modalities]]
            logits = model(mod_inputs)
            all_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
            all_targets.append(batch[-1].numpy())
    return compute_metrics(np.concatenate(all_targets), np.concatenate(all_preds))


def run_lstm_experiment(
    preset_name: str,
    selected_modalities: List[str],
    modality_indices: Dict[str, List[int]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    target_classes: List[str],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    """Train and evaluate ModalityLateFusionNet with class weights and early stopping."""
    mod_dims = [len(modality_indices[m]) for m in selected_modalities]
    total_feats = sum(mod_dims)
    print(f"\n--- [lstm_nn] Preset: {preset_name} | Modalities: {selected_modalities} | Feats: {total_feats} ---")

    train_ds = TensorDataset(*slice_modalities(X_train, modality_indices, selected_modalities), torch.from_numpy(y_train))
    val_ds = TensorDataset(*slice_modalities(X_val, modality_indices, selected_modalities), torch.from_numpy(y_val))
    test_ds = TensorDataset(*slice_modalities(X_test, modality_indices, selected_modalities), torch.from_numpy(y_test))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = ModalityLateFusionNet(
        modality_dims=mod_dims,
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        lstm_hidden=args.lstm_hidden,
        dropout=args.dropout,
        input_noise=args.input_noise,
    ).to(device)

    class_weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_f1 = -1.0
    best_state = None
    no_improve = 0
    start_t = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            mod_inputs = [t.to(device) for t in batch[: len(selected_modalities)]]
            targets = batch[-1].to(device)

            optimizer.zero_grad()
            logits = model(mod_inputs)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * targets.size(0)

        avg_loss = total_loss / len(train_ds)
        val_m = evaluate_torch_model(model, val_loader, len(selected_modalities), device)
        scheduler.step(val_m["macro_f1"])

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"  Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_m['acc']:.4f} | Val Macro-F1: {val_m['macro_f1']:.4f}"
        )
        if no_improve >= args.patience:
            print(f"  Early stopping at epoch {epoch} (no val Macro-F1 improvement for {args.patience} epochs).")
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_m = evaluate_torch_model(model, test_loader, len(selected_modalities), device)
    elapsed = time.time() - start_t
    _print_test_report("lstm_nn", preset_name, target_classes, test_m, elapsed)

    return _format_result("lstm_nn", preset_name, selected_modalities, total_feats, best_val_f1, test_m, elapsed)


def run_sklearn_experiment(
    model_name: str,
    preset_name: str,
    selected_modalities: List[str],
    modality_indices: Dict[str, List[int]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_classes: List[str],
    args: argparse.Namespace,
) -> Dict[str, object]:
    """Train and evaluate a regularized scikit-learn baseline (logreg or hgb)."""
    X_tr = get_flat_feature_matrix(X_train, modality_indices, selected_modalities)
    X_va = get_flat_feature_matrix(X_val, modality_indices, selected_modalities)
    X_te = get_flat_feature_matrix(X_test, modality_indices, selected_modalities)
    total_feats = X_tr.shape[1]

    print(f"\n--- [{model_name}] Preset: {preset_name} | Modalities: {selected_modalities} | Feats: {total_feats} ---")
    start_t = time.time()

    if model_name == "logreg":
        clf = LogisticRegression(
            C=0.05,
            max_iter=500,
            class_weight="balanced",
            random_state=args.seed,
        )
        clf.fit(X_tr, y_train)
    elif model_name == "hgb":
        sample_w = compute_sample_weight("balanced", y_train)
        clf = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            l2_regularization=5.0,
            min_samples_leaf=max(20, min(200, len(X_tr) // 100)),
            early_stopping=True,
            validation_fraction=0.1,
            random_state=args.seed,
        )
        clf.fit(X_tr, y_train, sample_weight=sample_w)
    else:
        raise ValueError(f"Unknown sklearn model: {model_name}")

    val_m = compute_metrics(y_val, clf.predict(X_va))
    test_m = compute_metrics(y_test, clf.predict(X_te))
    elapsed = time.time() - start_t

    print(f"  Val Acc: {val_m['acc']:.4f} | Val Macro-F1: {val_m['macro_f1']:.4f}")
    _print_test_report(model_name, preset_name, target_classes, test_m, elapsed)

    return _format_result(model_name, preset_name, selected_modalities, total_feats, val_m["macro_f1"], test_m, elapsed)


def _print_test_report(
    model_name: str, preset_name: str, target_classes: List[str], test_m: Dict[str, object], elapsed: float
) -> None:
    print(
        f"--> [{model_name} | {preset_name}] Test Acc: {test_m['acc']:.4f} | "
        f"Test Macro-F1: {test_m['macro_f1']:.4f} | Test Weighted-F1: {test_m['weighted_f1']:.4f} | "
        f"Time: {elapsed:.1f}s"
    )
    print(f"    Per-class F1 ({target_classes}): {test_m['per_class_f1']}")
    print(f"    Confusion Matrix:\n{test_m['cm']}")


def _format_result(
    model_name: str,
    preset_name: str,
    selected_modalities: List[str],
    total_feats: int,
    val_macro_f1: float,
    test_m: Dict[str, object],
    elapsed: float,
) -> Dict[str, object]:
    return {
        "model": model_name,
        "preset": preset_name,
        "modalities": ",".join(selected_modalities),
        "num_features": total_feats,
        "best_val_macro_f1": round(float(val_macro_f1), 4),
        "test_accuracy": round(float(test_m["acc"]), 4),
        "test_macro_f1": round(float(test_m["macro_f1"]), 4),
        "test_weighted_f1": round(float(test_m["weighted_f1"]), 4),
        "per_class_f1": test_m["per_class_f1"],
        "train_seconds": round(float(elapsed), 2),
    }


def run_smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    """Verify all model families and presets end-to-end on synthetic 210-feature data."""
    print("[SMOKE TEST] Running synthetic 210-feature ablation verification...")
    modality_indices = {
        "EEG": list(range(0, 65)),
        "BVP_PPG": list(range(65, 78)),
        "GSR": list(range(78, 86)),
        "HR": list(range(86, 94)),
        "IBI": list(range(94, 102)),
        "BEHAVIOR": list(range(102, 142)),
        "EEG_POWER": list(range(142, 194)),
        "EMOTIV_METRICS": list(range(194, 210)),
    }
    rng = np.random.default_rng(args.seed)
    X_tr = rng.standard_normal((300, 210), dtype=np.float32)
    y_tr = rng.integers(0, 3, size=(300,), dtype=np.int64)
    X_va = rng.standard_normal((60, 210), dtype=np.float32)
    y_va = rng.integers(0, 3, size=(60,), dtype=np.int64)
    X_te = rng.standard_normal((60, 210), dtype=np.float32)
    y_te = rng.integers(0, 3, size=(60,), dtype=np.int64)

    args.epochs = 2
    for model_name in args.models:
        for preset in args.presets:
            mods = ABLATION_PRESETS[preset]
            if model_name == "lstm_nn":
                run_lstm_experiment(
                    preset, mods, modality_indices, X_tr, y_tr, X_va, y_va, X_te, y_te, 3, ["low", "high", "medium"], args, device
                )
            else:
                run_sklearn_experiment(
                    model_name, preset, mods, modality_indices, X_tr, y_tr, X_va, y_va, X_te, y_te, ["low", "high", "medium"], args
                )
    print("\n[SMOKE TEST] Passed all models and presets cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Modality-Ablation Workload Classification Suite")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR, help="Directory with train/val/test.npz")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lstm_nn", "logreg", "hgb"],
        choices=["lstm_nn", "logreg", "hgb"],
        help="Models to compare",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=list(ABLATION_PRESETS.keys()),
        choices=list(ABLATION_PRESETS.keys()),
        help="Ablation presets to run",
    )
    parser.add_argument("--modalities", nargs="+", default=None, help="Custom list of modalities to run")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--embed_dim", type=int, default=24)
    parser.add_argument("--lstm_hidden", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--input_noise", type=float, default=0.05)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_csv", type=str, default="ablation_results.csv")
    parser.add_argument("--out_json", type=str, default="ablation_results.json")
    parser.add_argument("--smoke_test", action="store_true", help="Run synthetic verification without dataset files")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.smoke_test:
        run_smoke_test(args, device)
        return

    summary_path = os.path.join(args.data_dir, "dataset_summary.json")
    scaler_path = os.path.join(args.data_dir, "scaler.json")
    modality_indices, target_classes = build_modality_feature_indices(summary_path, scaler_path)

    print("Loading train/val/test .npz files...")
    X_train, y_train_raw = _extract_xy_from_npz(os.path.join(args.data_dir, "train.npz"))
    X_val, y_val_raw = _extract_xy_from_npz(os.path.join(args.data_dir, "val.npz"))
    X_test, y_test_raw = _extract_xy_from_npz(os.path.join(args.data_dir, "test.npz"))

    y_train, y_val, y_test, target_classes = encode_labels(y_train_raw, y_val_raw, y_test_raw, target_classes)
    num_classes = len(target_classes)
    print(
        f"Loaded shapes -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape} | "
        f"Classes ({num_classes}): {target_classes}"
    )

    experiments: List[Tuple[str, List[str]]] = (
        [("custom", args.modalities)] if args.modalities else [(p, ABLATION_PRESETS[p]) for p in args.presets]
    )

    results = []
    for model_name in args.models:
        for preset_name, mods in experiments:
            if model_name == "lstm_nn":
                res = run_lstm_experiment(
                    preset_name,
                    mods,
                    modality_indices,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    num_classes,
                    target_classes,
                    args,
                    device,
                )
            else:
                res = run_sklearn_experiment(
                    model_name,
                    preset_name,
                    mods,
                    modality_indices,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    target_classes,
                    args,
                )
            results.append(res)

    csv_fields = [k for k in results[0].keys() if k != "per_class_f1"]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n======================== ABLATION SUMMARY ========================")
    for r in results:
        print(
            f"{r['model']:8s} | {r['preset']:15s} | feats={r['num_features']:3d} | "
            f"val_f1={r['best_val_macro_f1']:.4f} | "
            f"test_acc={r['test_accuracy']:.4f} | "
            f"test_macro_f1={r['test_macro_f1']:.4f} | "
            f"test_weighted_f1={r['test_weighted_f1']:.4f}"
        )
    print(f"Saved results to {args.out_csv} and {args.out_json}")


if __name__ == "__main__":
    main()

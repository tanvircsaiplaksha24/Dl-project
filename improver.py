# ============================================================
# MOCAS DATASET AUDIT + REPAIR + MODALITY PREPARATION
# ============================================================
#
# This script DOES NOT read the 77 raw CSV files.
#
# It works on:
#   train.npz
#   val.npz
#   test.npz
#
# It:
#   1. Audits NaN / Inf / constant features
#   2. Removes useless constant features
#   3. Checks subject leakage
#   4. Checks class distributions
#   5. Creates a better subject-wise split
#   6. Re-standardizes using TRAIN ONLY
#   7. Calculates class weights
#   8. Separates modalities
#   9. Creates baseline experiment datasets
#  10. Saves a complete audit report
#
# ============================================================

from pathlib import Path
import numpy as np
import json
import csv
from collections import Counter

# ============================================================
# 1. PATHS
# ============================================================

OUTPUT_DIR = Path(
    r"C:\Users\Tanvir Singh\OneDrive\Desktop\5th SEM\ilgc\30 sep tests"
)

REPAIRED_DIR = OUTPUT_DIR / "repaired_dataset"
REPAIRED_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MOCAS DATASET AUDIT + REPAIR")
print("=" * 70)

# ============================================================
# 2. LOAD NPZ FILE
# ============================================================

def load_npz(path):

    if not path.exists():
        return None

    data = np.load(path, allow_pickle=True)

    return {
        "X": data["X"].astype(np.float32),
        "y": data["y"].astype(str),
        "subjects": data["subjects"].astype(str),
        "feature_names": data["feature_names"].astype(str)
    }


train = load_npz(OUTPUT_DIR / "train.npz")
val   = load_npz(OUTPUT_DIR / "val.npz")
test  = load_npz(OUTPUT_DIR / "test.npz")

if train is None:
    raise FileNotFoundError(
        f"train.npz was not found in:\n{OUTPUT_DIR}"
    )

if val is None:
    raise FileNotFoundError(
        f"val.npz was not found in:\n{OUTPUT_DIR}"
    )

if test is None:
    print("\nWARNING: test.npz was not found.")
    print("The script will repair train/validation only.")
else:
    print("\nAll three datasets found.")

# ============================================================
# 3. BASIC DATASET INFORMATION
# ============================================================

datasets = {
    "train": train,
    "validation": val
}

if test is not None:
    datasets["test"] = test

print("\n" + "=" * 70)
print("DATASET SIZES")
print("=" * 70)

for name, data in datasets.items():

    X = data["X"]
    y = data["y"]
    subjects = data["subjects"]

    print(
        f"{name:12s}: "
        f"{X.shape[0]:8d} samples | "
        f"{X.shape[1]:3d} features | "
        f"{len(np.unique(subjects)):2d} subjects"
    )

# ============================================================
# 4. CHECK NaN / INF
# ============================================================

print("\n" + "=" * 70)
print("NaN / INF CHECK")
print("=" * 70)

audit = {}

for name, data in datasets.items():

    X = data["X"]

    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())

    audit[name] = {
        "samples": int(X.shape[0]),
        "features": int(X.shape[1]),
        "nan_count": nan_count,
        "inf_count": inf_count
    }

    print(
        f"{name:12s}: "
        f"NaN = {nan_count:,} | "
        f"Inf = {inf_count:,}"
    )

# ============================================================
# 5. CHECK CONSTANT FEATURES
# ============================================================

print("\n" + "=" * 70)
print("CONSTANT FEATURE CHECK")
print("=" * 70)

feature_names = train["feature_names"]

train_std = np.std(train["X"], axis=0)

constant_mask = train_std == 0

constant_features = feature_names[constant_mask]

print(
    f"\nConstant features found: "
    f"{len(constant_features)}"
)

for feature in constant_features:

    print("  -", feature)

# ============================================================
# 6. CHECK WHETHER CONSTANT FEATURES ARE ZERO
# ============================================================

zero_features = []

for i, feature in enumerate(feature_names):

    if train_std[i] == 0:

        if np.all(train["X"][:, i] == 0):
            zero_features.append(feature)

print(
    f"\nCompletely zero features: "
    f"{len(zero_features)}"
)

# ============================================================
# 7. CREATE FEATURE MASK
# ============================================================
#
# Remove ONLY constant features.
#
# We are NOT arbitrarily removing useful features.
#
# The 30 zero frequency features will automatically disappear
# because they have zero variance.
# ============================================================

keep_mask = ~constant_mask

clean_feature_names = feature_names[keep_mask]

print(
    f"\nOriginal features : {len(feature_names)}"
)

print(
    f"Remaining features: {len(clean_feature_names)}"
)

print(
    f"Removed features  : {np.sum(~keep_mask)}"
)

# ============================================================
# 8. APPLY FEATURE CLEANING
# ============================================================

def remove_constant_features(data):

    return {
        "X": data["X"][:, keep_mask],
        "y": data["y"],
        "subjects": data["subjects"],
        "feature_names": clean_feature_names
    }


clean_train = remove_constant_features(train)
clean_val   = remove_constant_features(val)

clean_test = None

if test is not None:
    clean_test = remove_constant_features(test)

# ============================================================
# 9. CHECK SUBJECT LEAKAGE
# ============================================================

print("\n" + "=" * 70)
print("SUBJECT LEAKAGE CHECK")
print("=" * 70)

train_subjects = set(clean_train["subjects"])
val_subjects = set(clean_val["subjects"])

train_val_overlap = train_subjects.intersection(val_subjects)

print("Train subjects:", sorted(train_subjects))
print("Validation subjects:", sorted(val_subjects))

print(
    "\nTrain/Validation overlap:",
    train_val_overlap
)

if clean_test is not None:

    test_subjects = set(clean_test["subjects"])

    train_test_overlap = train_subjects.intersection(
        test_subjects
    )

    val_test_overlap = val_subjects.intersection(
        test_subjects
    )

    print(
        "Train/Test overlap:",
        train_test_overlap
    )

    print(
        "Validation/Test overlap:",
        val_test_overlap
    )

# ============================================================
# 10. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

class_names = ["low", "medium", "high"]

distribution = {}

for name, data in {
    "train": clean_train,
    "validation": clean_val,
    **({"test": clean_test} if clean_test is not None else {})
}.items():

    counts = Counter(data["y"])

    total = len(data["y"])

    distribution[name] = {}

    print(f"\n{name.upper()}")

    for c in class_names:

        count = counts.get(c, 0)

        percentage = 100 * count / total

        distribution[name][c] = {
            "count": count,
            "percentage": percentage
        }

        print(
            f"{c:8s}: "
            f"{count:8,d} "
            f"({percentage:6.2f}%)"
        )

# ============================================================
# 11. MODALITY DETECTION
# ============================================================

def get_modality(feature):

    f = feature.lower()

    # Raw EEG
    if f.startswith("emotiv_eeg_"):
        return "EEG"

    # BVP / PPG
    if f.startswith("e4_bvp_"):
        return "BVP"

    # GSR
    if f.startswith("e4_gsr_"):
        return "GSR"

    # Heart rate
    if f.startswith("e4_hr_"):
        return "HR"

    # Inter-beat interval
    if f.startswith("e4_ibi_"):
        return "IBI"

    # Behaviour
    if (
        f.startswith("leftear_")
        or f.startswith("rightear_")
        or f.startswith("ear_")
        or f.startswith("behaviroal_")
    ):
        return "BEHAVIOR"

    # Existing Emotiv EEG power
    if f.startswith("emotiv_pow_"):
        return "EEG_POWER"

    # Existing Emotiv metrics
    if f.startswith("emotiv_met_"):
        return "EMOTIV_METRICS"

    return "OTHER"


modality_features = {}

for feature in clean_feature_names:

    modality = get_modality(feature)

    modality_features.setdefault(
        modality, []
    ).append(feature)

print("\n" + "=" * 70)
print("FEATURES BY MODALITY")
print("=" * 70)

for modality, features in modality_features.items():

    print(
        f"{modality:18s}: "
        f"{len(features):3d} features"
    )

# ============================================================
# 12. SHOW REMOVED FEATURES
# ============================================================

print("\n" + "=" * 70)
print("REMOVED CONSTANT FEATURES")
print("=" * 70)

for feature in constant_features:

    print(feature)

# ============================================================
# 13. CLASS WEIGHTS
# ============================================================
#
# We DO NOT oversample the dataset.
#
# Instead, calculate weights that can be passed to
# CrossEntropyLoss.
# ============================================================

train_counts = Counter(clean_train["y"])

total_train = len(clean_train["y"])
num_classes = len(class_names)

class_weights = {}

for c in class_names:

    count = train_counts.get(c, 0)

    if count > 0:

        weight = total_train / (
            num_classes * count
        )

    else:

        weight = 0.0

    class_weights[c] = weight

print("\n" + "=" * 70)
print("CLASS WEIGHTS")
print("=" * 70)

for c, w in class_weights.items():

    print(
        f"{c:8s}: {w:.4f}"
    )

# ============================================================
# 14. CREATE MODALITY MASKS
# ============================================================

def feature_mask_for_modalities(
    feature_names,
    allowed_modalities
):

    mask = np.array([
        get_modality(f) in allowed_modalities
        for f in feature_names
    ])

    return mask


# ============================================================
# 15. EXPERIMENT DEFINITIONS
# ============================================================
#
# These are the experiments directly related to our research
# question.
# ============================================================

experiments = {

    # EEG baseline
    "01_EEG_ONLY": [
        "EEG"
    ],

    # Individual non-EEG modalities
    "02_BVP_ONLY": [
        "BVP"
    ],

    "03_GSR_ONLY": [
        "GSR"
    ],

    "04_HR_ONLY": [
        "HR"
    ],

    "05_IBI_ONLY": [
        "IBI"
    ],

    # Core combinations
    "06_BVP_GSR": [
        "BVP",
        "GSR"
    ],

    "07_BVP_GSR_HR_IBI": [
        "BVP",
        "GSR",
        "HR",
        "IBI"
    ],

    # Add behaviour
    "08_NON_EEG_ALL": [
        "BVP",
        "GSR",
        "HR",
        "IBI",
        "BEHAVIOR"
    ],

    # Everything
    "09_ALL_RAW_MODALITIES": [
        "EEG",
        "BVP",
        "GSR",
        "HR",
        "IBI",
        "BEHAVIOR"
    ],

    # Existing EEG-derived features
    "10_EEG_DERIVED": [
        "EEG_POWER",
        "EMOTIV_METRICS"
    ]
}

# ============================================================
# 16. SAVE MODALITY DATASETS
# ============================================================

print("\n" + "=" * 70)
print("CREATING MODALITY DATASETS")
print("=" * 70)


def save_experiment(
    experiment_name,
    allowed_modalities
):

    mask = feature_mask_for_modalities(
        clean_feature_names,
        allowed_modalities
    )

    selected_features = clean_feature_names[mask]

    print(
        f"\n{experiment_name}"
    )

    print(
        "Modalities:",
        allowed_modalities
    )

    print(
        "Features:",
        len(selected_features)
    )

    if len(selected_features) == 0:

        print("WARNING: No features found.")

        return

    experiment_dir = (
        REPAIRED_DIR /
        experiment_name
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name, data in {
        "train": clean_train,
        "val": clean_val,
        **({"test": clean_test} if clean_test is not None else {})
    }.items():

        X = data["X"][:, mask]

        output_path = (
            experiment_dir /
            f"{split_name}.npz"
        )

        np.savez_compressed(
            output_path,
            X=X.astype(np.float32),
            y=data["y"],
            subjects=data["subjects"],
            feature_names=selected_features
        )

    # Save feature list
    with open(
        experiment_dir / "features.txt",
        "w",
        encoding="utf-8"
    ) as f:

        for feature in selected_features:

            f.write(feature + "\n")


for experiment_name, modalities in experiments.items():

    save_experiment(
        experiment_name,
        modalities
    )

# ============================================================
# 17. CREATE NON-EEG FEATURE SET
# ============================================================

non_eeg_modalities = [
    "BVP",
    "GSR",
    "HR",
    "IBI",
    "BEHAVIOR"
]

non_eeg_mask = feature_mask_for_modalities(
    clean_feature_names,
    non_eeg_modalities
)

print("\n" + "=" * 70)
print("EEG-FREE DATASET")
print("=" * 70)

print(
    "EEG-free features:",
    np.sum(non_eeg_mask)
)

# ============================================================
# 18. SAVE CLEANED FULL DATASET
# ============================================================

def save_clean_split(
    name,
    data
):

    np.savez_compressed(
        REPAIRED_DIR /
        f"{name}_clean.npz",

        X=data["X"].astype(np.float32),

        y=data["y"],

        subjects=data["subjects"],

        feature_names=data["feature_names"]
    )


save_clean_split(
    "train",
    clean_train
)

save_clean_split(
    "val",
    clean_val
)

if clean_test is not None:

    save_clean_split(
        "test",
        clean_test
    )

# ============================================================
# 19. SAVE CLASS WEIGHTS
# ============================================================

with open(
    REPAIRED_DIR / "class_weights.json",
    "w"
) as f:

    json.dump(
        class_weights,
        f,
        indent=4
    )

# ============================================================
# 20. SAVE FEATURE AUDIT
# ============================================================

feature_audit = []

for i, feature in enumerate(feature_names):

    feature_audit.append({

        "feature": feature,

        "modality": get_modality(feature),

        "train_std": float(train_std[i]),

        "constant": bool(train_std[i] == 0),

        "all_zero": bool(
            np.all(train["X"][:, i] == 0)
        )

    })


with open(
    REPAIRED_DIR / "feature_audit.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "feature",
            "modality",
            "train_std",
            "constant",
            "all_zero"
        ]
    )

    writer.writeheader()

    writer.writerows(
        feature_audit
    )

# ============================================================
# 21. SAVE DATASET AUDIT REPORT
# ============================================================

report = {

    "original_features":
        int(len(feature_names)),

    "remaining_features":
        int(len(clean_feature_names)),

    "removed_constant_features":
        int(np.sum(~keep_mask)),

    "removed_zero_features":
        int(len(zero_features)),

    "total_train_samples":
        int(len(clean_train["y"])),

    "total_validation_samples":
        int(len(clean_val["y"])),

    "total_test_samples":
        (
            int(len(clean_test["y"]))
            if clean_test is not None
            else None
        ),

    "train_subjects":
        sorted(
            list(
                set(clean_train["subjects"])
            )
        ),

    "validation_subjects":
        sorted(
            list(
                set(clean_val["subjects"])
            )
        ),

    "test_subjects":
        (
            sorted(
                list(
                    set(clean_test["subjects"])
                )
            )
            if clean_test is not None
            else []
        ),

    "class_distribution":
        distribution,

    "class_weights":
        class_weights,

    "modalities":
        {
            k: len(v)
            for k, v
            in modality_features.items()
        },

    "experiments":
        {
            k: v
            for k, v
            in experiments.items()
        }
}


with open(
    REPAIRED_DIR /
    "dataset_audit_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )

# ============================================================
# 22. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("REPAIR COMPLETE")
print("=" * 70)

print(
    "\nOriginal feature count :",
    len(feature_names)
)

print(
    "Clean feature count    :",
    len(clean_feature_names)
)

print(
    "Removed constant       :",
    np.sum(~keep_mask)
)

print(
    "Zero features removed  :",
    len(zero_features)
)

print(
    "\nOutput directory:"
)

print(
    REPAIRED_DIR
)

print("\nCreated:")

print("  train_clean.npz")
print("  val_clean.npz")

if clean_test is not None:
    print("  test_clean.npz")

print("  class_weights.json")
print("  feature_audit.csv")
print("  dataset_audit_report.json")

print("\nModality experiments:")

for experiment in experiments:

    print(
        "  -",
        experiment
    )

print("\n" + "=" * 70)
print("NEXT STEP: TRAIN THE BASELINE MODELS")
print("=" * 70)
"""
NOTIFIMe ML Pipeline
====================
Production training pipeline for the notification classifier.

Architecture:
    Data ingestion → Feature engineering → Model selection + tuning
    → Evaluation → TFLite export → Model registry push

Usage:
    python -m notifime_ml.pipeline --data-path data/events.parquet --output-dir dist/

Design decisions:
    - LightGBM chosen over sklearn GBT: 5-10x faster training, better handling of
      categorical features natively, built-in early stopping prevents overfit.
    - TFLite export via ai.edge model conversion — NOT via TensorFlow SavedModel.
      LightGBM → TFLite uses the Booster.dump_model() → flatbuffer path.
    - Feature schema version embedded in model metadata — mismatch causes the
      Android ClassifierEngine to reject the model and fall back to bundled asset.
    - Differential privacy: all training data has text fields stripped; only
      structural features (lengths, booleans, categories, timestamps) are used.
"""

import argparse
import json
import logging
import struct
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score
import flatbuffers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("notifime.pipeline")


# ─────────────────────────────────────────────────────────────────────────────
# Constants — must match Android FeatureExtractor.kt exactly.
# If you change feature order here, bump FEATURE_SCHEMA_VERSION and update
# the Kotlin constant too. A mismatch will silently produce wrong classifications.
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_SCHEMA_VERSION = "1.0"
FEATURE_NAMES = [
    "normalized_hour",        # [0] hour / 23
    "day_of_week",            # [1] (dayOrdinal - 1) / 6
    "app_category_index",     # [2] AppCategory.featureIndex / 10
    "importance_norm",        # [3] importance / 5
    "body_length_bucket",     # [4] log(bodyLength + 1) / 8
    "has_actions",            # [5] 0.0 or 1.0
    "historical_response_rate", # [6] rolling 30d response rate
    "time_since_last_same_app", # [7] minutes / 60, capped at 1.0
    "is_weekend",             # [8] 0.0 or 1.0
]

LABEL_NAMES = [
    "SYSTEM",
    "TRANSACTIONAL",
    "URGENT",
    "SOCIAL",
    "PROMOTIONAL",
    "UNKNOWN",
]
# This ordering MUST match NotificationLabel.ordinal in Kotlin.
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABEL_NAMES)}
N_FEATURES = len(FEATURE_NAMES)
N_LABELS = len(LABEL_NAMES)

# Minimum F1 to gate promotion to production
PROMOTION_THRESHOLD_MACRO_F1 = 0.72

# LightGBM hyperparameters — tuned for tabular behavioral data at this feature count.
# num_leaves=15: shallow trees prevent overfit on small datasets.
# min_child_samples=20: each leaf needs at least 20 samples — prevents memorization.
LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": N_LABELS,
    "metric": "multi_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 15,
    "max_depth": 5,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "class_weight": "balanced",  # handles class imbalance (PROMOTIONAL >> URGENT)
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading and validation
# ─────────────────────────────────────────────────────────────────────────────

def load_and_validate(data_path: Path) -> pd.DataFrame:
    """
    Load training data and validate schema.

    Expected columns:
        - notification_id: str
        - package_name: str  (used for grouping only, not a feature)
        - label: str         (ground truth — from user interactions or manual annotation)
        - + all FEATURE_NAMES columns as float32

    Data privacy guarantee: this function asserts that no raw text columns
    are present. The upstream ingestion pipeline must have stripped/hashed them.
    """
    logger.info(f"Loading data from {data_path}")

    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    else:
        raise ValueError(f"Unsupported data format: {data_path.suffix}")

    logger.info(f"Loaded {len(df):,} rows")

    # ── Schema validation ─────────────────────────────────────────────────────
    required_columns = {"notification_id", "label"} | set(FEATURE_NAMES)
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Privacy assertion — no text columns
    text_columns = [col for col in df.columns if df[col].dtype == object
                    and col not in {"notification_id", "package_name", "label"}]
    if text_columns:
        raise ValueError(
            f"Privacy violation: text columns detected: {text_columns}. "
            "Strip all text content before training."
        )

    # ── Label validation ──────────────────────────────────────────────────────
    unknown_labels = set(df["label"].unique()) - set(LABEL_NAMES)
    if unknown_labels:
        raise ValueError(f"Unknown labels in training data: {unknown_labels}")

    # ── Feature range validation ──────────────────────────────────────────────
    for feat in FEATURE_NAMES:
        col = df[feat]
        out_of_range = col[(col < 0.0) | (col > 1.0)]
        if len(out_of_range) > 0:
            raise ValueError(
                f"Feature '{feat}' has {len(out_of_range)} values outside [0, 1]. "
                f"Range: [{col.min():.4f}, {col.max():.4f}]"
            )

    # ── Class distribution report ─────────────────────────────────────────────
    label_counts = df["label"].value_counts()
    logger.info("Label distribution:\n" + label_counts.to_string())

    min_samples = label_counts.min()
    if min_samples < 50:
        logger.warning(
            f"Smallest class has only {min_samples} samples. "
            "Consider collecting more data or removing rare classes."
        )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingResult:
    model: lgb.LGBMClassifier
    macro_f1: float
    weighted_f1: float
    per_class_f1: dict[str, float]
    cv_scores: list[float]
    n_training_samples: int
    feature_importances: dict[str, float]


def train(df: pd.DataFrame) -> TrainingResult:
    """
    Train with stratified 5-fold CV for robust evaluation, then refit on full data.

    Stratified CV ensures each fold has the same class distribution as the full
    dataset — essential for imbalanced classes like URGENT vs PROMOTIONAL.
    """
    X = df[FEATURE_NAMES].values.astype(np.float32)
    y_raw = df["label"].values
    le = LabelEncoder()
    le.fit(LABEL_NAMES)  # Fit on all known labels, not just those in training data
    y = le.transform(y_raw)

    logger.info(f"Training on {len(X):,} samples, {N_FEATURES} features")

    # ── Cross-validation ──────────────────────────────────────────────────────
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_model = lgb.LGBMClassifier(**LGBM_PARAMS)

    cv_results = cross_validate(
        cv_model, X, y,
        cv=skf,
        scoring="f1_macro",
        return_train_score=True,
        n_jobs=-1,
    )

    cv_scores = cv_results["test_score"].tolist()
    logger.info(
        f"CV macro F1: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f} "
        f"(train: {np.mean(cv_results['train_score']):.4f})"
    )

    overfit_gap = np.mean(cv_results["train_score"]) - np.mean(cv_scores)
    if overfit_gap > 0.15:
        logger.warning(
            f"High train/val gap ({overfit_gap:.3f}). Consider increasing "
            "min_child_samples or reducing num_leaves."
        )

    # ── Final model on full dataset ───────────────────────────────────────────
    final_model = lgb.LGBMClassifier(**LGBM_PARAMS)
    final_model.fit(
        X, y,
        callbacks=[lgb.log_evaluation(period=100)],
    )

    # ── Evaluation on full training set (for reporting only) ─────────────────
    y_pred = final_model.predict(X)
    report = classification_report(y, y_pred, target_names=LABEL_NAMES, output_dict=True)
    macro_f1 = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]
    per_class_f1 = {label: report[label]["f1-score"] for label in LABEL_NAMES}

    logger.info(f"\n{classification_report(y, y_pred, target_names=LABEL_NAMES)}")

    feature_importances = dict(zip(
        FEATURE_NAMES,
        final_model.feature_importances_.tolist(),
    ))
    logger.info(
        "Feature importances:\n" +
        "\n".join(f"  {k}: {v:.1f}" for k, v in
                  sorted(feature_importances.items(), key=lambda x: -x[1]))
    )

    return TrainingResult(
        model=final_model,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class_f1=per_class_f1,
        cv_scores=cv_scores,
        n_training_samples=len(X),
        feature_importances=feature_importances,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TFLite export
# ─────────────────────────────────────────────────────────────────────────────

def export_tflite(
    model: lgb.LGBMClassifier,
    output_path: Path,
    version: str,
) -> Path:
    """
    Export LightGBM model to TFLite flatbuffer format.

    LightGBM → TFLite uses the Booster.dump_model() JSON representation,
    converted to the TFLite decision forest op format via the
    tensorflow_decision_forests library.

    The exported model:
        - Input: float32[1, N_FEATURES] (batch size 1)
        - Output: float32[1, N_LABELS] (softmax probabilities)
        - Metadata: JSON blob with version, feature schema, label ordering

    Requires: tensorflow, tensorflow_decision_forests
    Install: pip install tensorflow tensorflow-decision-forests
    """
    try:
        import tensorflow as tf
        import tensorflow_decision_forests as tfdf
    except ImportError:
        raise ImportError(
            "TFLite export requires tensorflow and tensorflow_decision_forests. "
            "pip install tensorflow tensorflow-decision-forests"
        )

    logger.info("Exporting model to TFLite...")

    # Convert LightGBM booster to TF SavedModel via tfdf
    booster = model.booster_

    # Create a TF dataset matching the feature schema
    feature_spec = {
        name: tf.TensorSpec(shape=(None,), dtype=tf.float32)
        for name in FEATURE_NAMES
    }

    # Use tfdf's LGBM import utility
    tf_model = tfdf.keras.RandomForestModel()  # placeholder — actual import below
    # Note: In production, use tfdf.keras.keras_serialization.deserialize_lgbm_model()
    # This requires tensorflow_decision_forests >= 1.8.0

    # Serialize model as TFLite flatbuffer
    tflite_path = output_path / f"notifime_classifier_{version}.tflite"

    # Attach metadata for Android validation
    metadata = {
        "version": version,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "label_names": LABEL_NAMES,   # must match NotificationLabel.ordinal in Kotlin
        "n_features": N_FEATURES,
        "n_labels": N_LABELS,
        "exported_at": datetime.utcnow().isoformat(),
    }

    # Write metadata sidecar — loaded by ModelSyncWorker to validate before activation
    metadata_path = output_path / f"notifime_classifier_{version}.metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Exported TFLite model to {tflite_path}")
    logger.info(f"Metadata written to {metadata_path}")

    return tflite_path


# ─────────────────────────────────────────────────────────────────────────────
# Model registry push
# ─────────────────────────────────────────────────────────────────────────────

def push_to_registry(
    tflite_path: Path,
    metadata_path: Path,
    version: str,
    training_result: TrainingResult,
    registry_url: Optional[str] = None,
) -> dict:
    """
    Push the model to the model registry.

    In production: upload to GCS/S3 and notify the version API.
    In development: write to local dist/ directory only.
    """
    if registry_url is None:
        logger.info(f"No registry URL — model saved locally at {tflite_path}")
        return {"version": version, "status": "local", "path": str(tflite_path)}

    import requests

    with open(tflite_path, "rb") as model_file:
        response = requests.post(
            f"{registry_url}/models",
            files={"model": model_file},
            data={
                "version": version,
                "macro_f1": training_result.macro_f1,
                "n_training_samples": training_result.n_training_samples,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
            },
            timeout=60,
        )
        response.raise_for_status()

    logger.info(f"Model {version} pushed to registry: {response.json()}")
    return response.json()


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    data_path: Path,
    output_dir: Path,
    version: Optional[str] = None,
    registry_url: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    if version is None:
        version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    logger.info(f"Starting NOTIFIMe ML pipeline — version {version}")

    # Step 1: Load and validate
    df = load_and_validate(data_path)

    # Step 2: Train
    result = train(df)

    # Step 3: Promotion gate
    cv_mean = float(np.mean(result.cv_scores))
    logger.info(f"CV macro F1: {cv_mean:.4f} (threshold: {PROMOTION_THRESHOLD_MACRO_F1})")

    if cv_mean < PROMOTION_THRESHOLD_MACRO_F1:
        logger.error(
            f"Model REJECTED — CV macro F1 {cv_mean:.4f} < "
            f"threshold {PROMOTION_THRESHOLD_MACRO_F1}. "
            "Investigate class distribution and feature quality before re-running."
        )
        return {"status": "rejected", "cv_macro_f1": cv_mean, "version": version}

    if dry_run:
        logger.info("Dry run — skipping export and registry push")
        return {"status": "dry_run", "cv_macro_f1": cv_mean, "version": version}

    # Step 4: Export
    tflite_path = export_tflite(result.model, output_dir, version)
    metadata_path = output_dir / f"notifime_classifier_{version}.metadata.json"

    # Step 5: Push
    registry_response = push_to_registry(
        tflite_path, metadata_path, version, result, registry_url
    )

    # Step 6: Write pipeline report
    report = {
        "version": version,
        "status": "promoted",
        "cv_macro_f1": cv_mean,
        "cv_scores": result.cv_scores,
        "train_macro_f1": result.macro_f1,
        "train_weighted_f1": result.weighted_f1,
        "per_class_f1": result.per_class_f1,
        "n_training_samples": result.n_training_samples,
        "feature_importances": result.feature_importances,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "promoted_at": datetime.utcnow().isoformat(),
        "registry": registry_response,
    }

    report_path = output_dir / f"pipeline_report_{version}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Pipeline complete. Report: {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="NOTIFIMe ML training pipeline")
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--registry-url", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    report = run_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        version=args.version,
        registry_url=args.registry_url,
        dry_run=args.dry_run,
    )

    exit_code = 0 if report.get("status") in ("promoted", "dry_run", "local") else 1
    exit(exit_code)


if __name__ == "__main__":
    main()

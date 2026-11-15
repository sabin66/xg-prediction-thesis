"""Export an evaluated final xG pipeline to joblib for the API.

The script rebuilds the exact training split recorded by
``07_train_final_logistic_regression.py`` (``--model logistic_regression``) or
``10_train_final_xgboost.py`` (``--model xgboost``, the default), fits
preprocessing and the model as one scikit-learn Pipeline, reloads the
artifact, and verifies P(is_goal=1) on a single held-out record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "processed" / "shots_model_input.csv"
DEFAULT_MODEL = "xgboost"

# Per model: split file written by the final training script and the
# joblib artifact loaded by the API.
MODEL_DEFAULT_PATHS = {
    "logistic_regression": {
        "split": (
            ROOT_DIR
            / "data"
            / "processed"
            / "final_logistic_regression"
            / "final_split_indices.csv"
        ),
        "output": ROOT_DIR / "api" / "models" / "xg_logistic_regression.joblib",
    },
    "xgboost": {
        "split": (
            ROOT_DIR
            / "data"
            / "processed"
            / "final_xgboost"
            / "final_split_indices.csv"
        ),
        "output": ROOT_DIR / "api" / "models" / "xg_xgboost.joblib",
    },
}

TARGET_COLUMN = "is_goal"
NUMERIC_COLUMNS = [
    "minute",
    "second",
    "x",
    "y",
    "distance_to_goal",
    "angle_to_goal",
]
BINARY_COLUMNS = ["under_pressure"]
CATEGORICAL_COLUMNS = [
    "shot_body_part",
    "shot_type",
    "shot_technique",
    "play_pattern",
]
FEATURE_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS
POSITIVE_CLASS_LABEL = 1


def create_logistic_regression_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            ("binary", "passthrough", BINARY_COLUMNS),
            (
                "categorical",
                OneHotEncoder(drop=None, handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    model = LogisticRegression(
        penalty="l2",
        C=0.1,
        solver="lbfgs",
        max_iter=5000,
        tol=1e-4,
        class_weight=None,
        fit_intercept=True,
        random_state=29,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def create_xgboost_pipeline() -> Pipeline:
    # Same configuration as 10_train_final_xgboost.py. Tree models need
    # no scaling, so numeric features are passed through unchanged.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_COLUMNS),
            ("binary", "passthrough", BINARY_COLUMNS),
            (
                "categorical",
                OneHotEncoder(drop=None, handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    model = XGBClassifier(
        n_estimators=272,
        learning_rate=0.05,
        max_depth=2,
        min_child_weight=5.0,
        gamma=0.0,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=1.0,
        max_delta_step=0,
        scale_pos_weight=1.0,
        tree_method="hist",
        objective="binary:logistic",
        eval_metric="logloss",
        importance_type="gain",
        n_jobs=-1,
        random_state=29,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


PIPELINE_FACTORIES = {
    "logistic_regression": create_logistic_regression_pipeline,
    "xgboost": create_xgboost_pipeline,
}


def _validate_data(data: pd.DataFrame) -> None:
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def _load_training_indices(split_path: Path, row_count: int) -> list[int]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Final split file not found: {split_path}")
    split = pd.read_csv(split_path)
    if not {"row_index", "split"}.issubset(split.columns):
        raise ValueError("Split file must contain row_index and split columns.")
    indices = split.loc[split["split"] == "train", "row_index"].astype(int)
    if indices.empty:
        raise ValueError("Split file contains no training rows.")
    if indices.duplicated().any() or not indices.between(0, row_count - 1).all():
        raise ValueError("Split file contains invalid training row indices.")
    return indices.tolist()


def export_pipeline(
    model_type: str,
    data_path: Path,
    split_path: Path,
    output_path: Path,
) -> dict[str, object]:
    data = pd.read_csv(data_path).reset_index(drop=True)
    _validate_data(data)
    train_indices = _load_training_indices(split_path, len(data))
    training_index_set = set(train_indices)
    test_indices = [
        index for index in data.index if index not in training_index_set
    ]
    if not test_indices:
        raise ValueError("The final split contains no held-out verification row.")

    pipeline = PIPELINE_FACTORIES[model_type]()
    pipeline.fit(
        data.loc[train_indices, FEATURE_COLUMNS],
        data.loc[train_indices, TARGET_COLUMN],
    )
    model_classes = list(pipeline.classes_)
    if POSITIVE_CLASS_LABEL not in model_classes:
        raise ValueError(
            f"Positive class {POSITIVE_CLASS_LABEL} missing from {model_classes}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)

    reloaded = joblib.load(output_path)
    actual_columns = list(reloaded.feature_names_in_)
    if actual_columns != FEATURE_COLUMNS:
        raise ValueError(
            "Reloaded feature columns differ from training columns: "
            f"{actual_columns}"
        )
    positive_class_index = list(reloaded.classes_).index(POSITIVE_CLASS_LABEL)
    example = data.loc[[test_indices[0]], FEATURE_COLUMNS]
    xg = float(reloaded.predict_proba(example)[0, positive_class_index])
    if not 0.0 <= xg <= 1.0:
        raise ValueError(f"Reloaded model returned invalid xG: {xg}")

    return {
        "status": "success",
        "model_type": model_type,
        "model_path": str(output_path),
        "training_rows": len(train_indices),
        "feature_columns": FEATURE_COLUMNS,
        "classes": [
            value.item() if hasattr(value, "item") else value
            for value in model_classes
        ],
        "positive_class": POSITIVE_CLASS_LABEL,
        "verification_xg": xg,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a final xG pipeline for the API."
    )
    parser.add_argument(
        "--model",
        choices=sorted(PIPELINE_FACTORIES),
        default=DEFAULT_MODEL,
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--split",
        type=Path,
        default=None,
        help="Defaults to the split file of the chosen model.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to api/models/xg_<model>.joblib.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    default_paths = MODEL_DEFAULT_PATHS[arguments.model]
    split_path = arguments.split or default_paths["split"]
    output_path = arguments.output or default_paths["output"]
    result = export_pipeline(
        arguments.model,
        arguments.data.resolve(),
        split_path.resolve(),
        output_path.resolve(),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

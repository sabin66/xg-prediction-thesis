"""Export the evaluated final logistic-regression pipeline to joblib.

The script rebuilds the exact training split recorded by
``07_train_final_logistic_regression.py``, fits preprocessing and the model as
one scikit-learn Pipeline, reloads the artifact, and verifies P(is_goal=1) on a
single held-out record.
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


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "processed" / "shots_model_input.csv"
DEFAULT_SPLIT_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "final_logistic_regression"
    / "final_split_indices.csv"
)
DEFAULT_OUTPUT_PATH = (
    ROOT_DIR / "api" / "models" / "xg_logistic_regression.joblib"
)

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


def create_pipeline() -> Pipeline:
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

    pipeline = create_pipeline()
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
        description="Export the final xG logistic-regression pipeline."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    result = export_pipeline(
        arguments.data.resolve(),
        arguments.split.resolve(),
        arguments.output.resolve(),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

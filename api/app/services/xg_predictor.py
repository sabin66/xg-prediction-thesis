"""Single-record prediction using the exported scikit-learn xG pipeline."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from .errors import AnalysisError, IssueCode


ROOT_DIR = Path(__file__).resolve().parents[3]
# XG_MODEL_PATH switches the model without code changes, e.g.
# api/models/xg_logistic_regression.joblib for the logistic regression.
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "XG_MODEL_PATH",
        ROOT_DIR / "api" / "models" / "xg_xgboost.joblib",
    )
)

FEATURE_COLUMNS = (
    "minute",
    "second",
    "x",
    "y",
    "distance_to_goal",
    "angle_to_goal",
    "under_pressure",
    "shot_body_part",
    "shot_type",
    "shot_technique",
    "play_pattern",
)
NUMERIC_COLUMNS = (
    "minute",
    "second",
    "x",
    "y",
    "distance_to_goal",
    "angle_to_goal",
    "under_pressure",
)
POSITIVE_CLASS_LABEL = 1

# Final pipeline step class name -> model name reported by the API.
MODEL_NAMES = {
    "LogisticRegression": "logistic_regression",
    "XGBClassifier": "xgboost",
}


class XGPredictor:
    """Validate model inputs and return P(is_goal=1)."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path).resolve()
        self.pipeline = self._load_pipeline()
        self.positive_class_index = self._validate_pipeline()
        self.model_name = self._resolve_model_name()

    def _resolve_model_name(self) -> str:
        steps = getattr(self.pipeline, "steps", None)
        estimator = steps[-1][1] if steps else self.pipeline
        class_name = type(estimator).__name__
        return MODEL_NAMES.get(class_name, class_name)

    def _load_pipeline(self) -> Any:
        if not self.model_path.is_file():
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The exported xG pipeline is missing.",
                details={"model_path": str(self.model_path)},
            )
        try:
            import joblib

            return joblib.load(self.model_path)
        except Exception as exc:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The exported xG pipeline could not be loaded.",
                details={
                    "model_path": str(self.model_path),
                    "cause": str(exc),
                },
            ) from exc

    def _validate_pipeline(self) -> int:
        if not callable(getattr(self.pipeline, "predict_proba", None)):
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG artifact does not expose predict_proba().",
            )

        actual_columns = tuple(
            str(column)
            for column in getattr(self.pipeline, "feature_names_in_", ())
        )
        if actual_columns != FEATURE_COLUMNS:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG pipeline feature columns do not match the application.",
                details={
                    "expected_columns": list(FEATURE_COLUMNS),
                    "actual_columns": list(actual_columns),
                },
            )

        classes = list(getattr(self.pipeline, "classes_", ()))
        if POSITIVE_CLASS_LABEL not in classes:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG pipeline does not contain the positive is_goal=1 class.",
                details={"classes": classes},
            )
        return classes.index(POSITIVE_CLASS_LABEL)

    def prepare_record(self, values: Mapping[str, Any]) -> Any:
        """Build a one-row DataFrame in the exact training-column order."""

        missing = [column for column in FEATURE_COLUMNS if column not in values]
        if missing:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG input record is missing required features.",
                details={"missing_columns": missing},
            )

        record = {column: values[column] for column in FEATURE_COLUMNS}
        for column in NUMERIC_COLUMNS:
            value = record[column]
            if isinstance(value, bool) and column != "under_pressure":
                raise AnalysisError(
                    IssueCode.PREDICTION_FAILED,
                    f"Feature '{column}' must be numeric, not boolean.",
                )
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise AnalysisError(
                    IssueCode.PREDICTION_FAILED,
                    f"Feature '{column}' must be numeric.",
                ) from exc
            if not math.isfinite(numeric_value):
                raise AnalysisError(
                    IssueCode.PREDICTION_FAILED,
                    f"Feature '{column}' must be finite.",
                )

        for column in ("minute", "second"):
            numeric_value = float(record[column])
            if not numeric_value.is_integer():
                raise AnalysisError(
                    IssueCode.PREDICTION_FAILED,
                    f"Feature '{column}' must be an integer.",
                )
            record[column] = int(numeric_value)

        pressure = record["under_pressure"]
        if isinstance(pressure, bool):
            record["under_pressure"] = int(pressure)
        elif float(pressure) in (0.0, 1.0):
            record["under_pressure"] = int(float(pressure))
        else:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "Feature 'under_pressure' must be boolean or 0/1.",
            )

        for column in set(FEATURE_COLUMNS).difference(NUMERIC_COLUMNS):
            value = record[column]
            if not isinstance(value, str) or not value.strip():
                raise AnalysisError(
                    IssueCode.PREDICTION_FAILED,
                    f"Feature '{column}' must be a non-empty string.",
                )
            record[column] = value.strip()

        try:
            import pandas as pd

            return pd.DataFrame([record], columns=FEATURE_COLUMNS)
        except Exception as exc:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG input record could not be constructed.",
                details={"cause": str(exc)},
            ) from exc

    def predict(self, values: Mapping[str, Any]) -> float:
        record = self.prepare_record(values)
        try:
            probabilities = self.pipeline.predict_proba(record)
            xg = float(probabilities[0, self.positive_class_index])
        except Exception as exc:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG model failed to calculate a probability.",
                details={"cause": str(exc)},
            ) from exc

        if not math.isfinite(xg) or not 0.0 <= xg <= 1.0:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG model returned an invalid probability.",
                details={"xg": xg},
            )
        return xg


@lru_cache(maxsize=None)
def get_xg_predictor(
    model_path: str = str(DEFAULT_MODEL_PATH),
) -> XGPredictor:
    """Load a given joblib model only once in the current process."""

    return XGPredictor(model_path)

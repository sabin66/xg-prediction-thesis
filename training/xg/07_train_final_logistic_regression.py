from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    brier_score_loss,
    log_loss
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXPERIMENT_NAME = "xg_final_models"

SHOTS_PATH = Path("data/processed/shots_model_input.csv")
TARGET_COLUMN = "is_goal"

NUMERIC_COLUMNS = [
    "minute",
    "second",
    "x",
    "y",
    "distance_to_goal",
    "angle_to_goal"
]

BINARY_COLUMNS = [
    "under_pressure"
]

CATEGORICAL_COLUMNS = [
    "shot_body_part",
    "shot_type",
    "shot_technique",
    "play_pattern"
]

FEATURE_COLUMNS = (
    NUMERIC_COLUMNS
    + BINARY_COLUMNS
    + CATEGORICAL_COLUMNS
)

# Ten sam końcowy podział należy później zastosować
# dla Logistic Regression, Random Forest oraz XGBoost.
FINAL_TEST_SIZE = 0.25
FINAL_SPLIT_RANDOM_STATE = 101
SHUFFLE_DATA = True

SCALER_WITH_MEAN = True
SCALER_WITH_STD = True

ONE_HOT_DROP = None
ONE_HOT_HANDLE_UNKNOWN = "ignore"

# Najlepsza konfiguracja wybrana na podstawie walidacji krzyżowej.
LOGISTIC_PENALTY = "elasticnet"
LOGISTIC_C = 10
LOGISTIC_SOLVER = "saga"
LOGISTIC_MAX_ITER = 5000
LOGISTIC_TOL = 1e-4
LOGISTIC_CLASS_WEIGHT = None
LOGISTIC_FIT_INTERCEPT = True
LOGISTIC_RANDOM_STATE = 29

DECISION_THRESHOLD = 0.5
POSITIVE_CLASS_LABEL = 1

LOGISTIC_L1_RATIO = 0.9

# Współczynnik jest uznawany za aktywny,
# gdy jego wartość bezwzględna przekracza ten próg.
COEFFICIENT_ACTIVE_THRESHOLD = 1e-8

CALIBRATION_N_BINS = 10
CALIBRATION_STRATEGY = "quantile"

FIGURE_WIDTH = 8
FIGURE_HEIGHT = 6
FIGURE_DPI = 150

RUN_NAME = (
    f"final_lr"
    f"_penalty-{LOGISTIC_PENALTY}"
    f"_c-{LOGISTIC_C:g}"
    + (
        f"_l1ratio-{LOGISTIC_L1_RATIO:g}"
        if LOGISTIC_PENALTY == "elasticnet"
        else ""
    )
    + f"_solver-{LOGISTIC_SOLVER}"
    f"_split-{FINAL_SPLIT_RANDOM_STATE}"
)

ARTIFACTS_DIRECTORY = Path(
    "data/processed/final_logistic_regression"
)

METRICS_PATH = ARTIFACTS_DIRECTORY / "metrics.json"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIRECTORY / "confusion_matrix.csv"
ROC_CURVE_PATH = ARTIFACTS_DIRECTORY / "roc_curve.png"
CALIBRATION_CURVE_PATH = ARTIFACTS_DIRECTORY / "calibration_curve.png"
PROBABILITY_HISTOGRAM_PATH = (
    ARTIFACTS_DIRECTORY / "probability_histogram.png"
)
COEFFICIENTS_PATH = ARTIFACTS_DIRECTORY / "feature_coefficients.csv"
PREDICTIONS_PATH = ARTIFACTS_DIRECTORY / "test_predictions.csv"
SPLIT_INDICES_PATH = ARTIFACTS_DIRECTORY / "final_split_indices.csv"


def validate_data_columns(data: pd.DataFrame) -> None:
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Brakujące kolumny w zbiorze danych: {missing_columns}"
        )

    if TARGET_COLUMN in FEATURE_COLUMNS:
        raise ValueError(
            f"Przeciek danych: target '{TARGET_COLUMN}' "
            "znajduje się na liście cech."
        )


def create_preprocessor() -> ColumnTransformer:
    numeric_transformer = StandardScaler(
        with_mean=SCALER_WITH_MEAN,
        with_std=SCALER_WITH_STD
    )

    categorical_transformer = OneHotEncoder(
        drop=ONE_HOT_DROP,
        handle_unknown=ONE_HOT_HANDLE_UNKNOWN
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_COLUMNS
            ),
            (
                "binary",
                "passthrough",
                BINARY_COLUMNS
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_COLUMNS
            )
        ],
        remainder="drop"
    )


def create_final_pipeline() -> Pipeline:
    model_parameters = {
        "penalty": LOGISTIC_PENALTY,
        "C": LOGISTIC_C,
        "solver": LOGISTIC_SOLVER,
        "max_iter": LOGISTIC_MAX_ITER,
        "tol": LOGISTIC_TOL,
        "class_weight": LOGISTIC_CLASS_WEIGHT,
        "fit_intercept": LOGISTIC_FIT_INTERCEPT,
        "random_state": LOGISTIC_RANDOM_STATE
    }

    if LOGISTIC_PENALTY == "elasticnet":
        model_parameters["l1_ratio"] = LOGISTIC_L1_RATIO

    model = LogisticRegression(**model_parameters)

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ]
    )


ARTIFACTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(SHOTS_PATH).reset_index(drop=True)
validate_data_columns(data)

X = data[FEATURE_COLUMNS].copy()
y = data[TARGET_COLUMN].copy()

all_indices = data.index.to_numpy()

train_indices, test_indices = train_test_split(
    all_indices,
    test_size=FINAL_TEST_SIZE,
    random_state=FINAL_SPLIT_RANDOM_STATE,
    shuffle=SHUFFLE_DATA,
    stratify=y
)

X_train = X.loc[train_indices].copy()
X_test = X.loc[test_indices].copy()

y_train = y.loc[train_indices].copy()
y_test = y.loc[test_indices].copy()

split_indices = pd.DataFrame(
    {
        "row_index": np.concatenate(
            [train_indices, test_indices]
        ),
        "split": (
            ["train"] * len(train_indices)
            + ["test"] * len(test_indices)
        )
    }
)

split_indices.to_csv(
    SPLIT_INDICES_PATH,
    index=False
)


mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name=RUN_NAME):

    pipeline = create_final_pipeline()

    # Trening na całym zbiorze treningowym, czyli na wszystkich
    # 75% danych pozostałych po odłożeniu końcowego testu.
    pipeline.fit(X_train, y_train)

    model = pipeline.named_steps["model"]
    model_classes = list(model.classes_)

    if POSITIVE_CLASS_LABEL not in model_classes:
        raise ValueError(
            f"Model nie zawiera klasy pozytywnej "
            f"{POSITIVE_CLASS_LABEL}. Dostępne klasy: {model_classes}"
        )

    positive_class_index = model_classes.index(
        POSITIVE_CLASS_LABEL
    )

    y_proba = pipeline.predict_proba(X_test)[
        :,
        positive_class_index
    ]

    y_pred = (
        y_proba >= DECISION_THRESHOLD
    ).astype(int)


    test_roc_auc = roc_auc_score(y_test, y_proba)
    test_log_loss = log_loss(y_test, y_proba)
    test_brier = brier_score_loss(y_test, y_proba)

    confusion = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    baseline_probability = float(y_train.mean())

    baseline_proba = np.full(
        shape=len(y_test),
        fill_value=baseline_probability
    )

    baseline_log_loss = log_loss(
        y_test,
        baseline_proba
    )

    baseline_brier = brier_score_loss(
        y_test,
        baseline_proba
    )


    feature_names = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    coefficients = model.coef_[0]

    if len(feature_names) != len(coefficients):
        raise ValueError(
            "Liczba nazw cech nie zgadza się z liczbą "
            "współczynników modelu."
        )

    coefficients_dataframe = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients)
        }
    )

    coefficients_dataframe["is_active"] = (
        coefficients_dataframe["absolute_coefficient"]
        > COEFFICIENT_ACTIVE_THRESHOLD
    )

    coefficients_dataframe = coefficients_dataframe.sort_values(
        by="absolute_coefficient",
        ascending=False
    )

    total_features = int(len(coefficients_dataframe))
    active_features = int(
        coefficients_dataframe["is_active"].sum()
    )
    inactive_features = total_features - active_features
    active_features_ratio = (
        active_features / total_features
        if total_features > 0
        else 0.0
    )

    coefficients_dataframe.to_csv(
        COEFFICIENTS_PATH,
        index=False
    )


    predictions_dataframe = pd.DataFrame(
        {
            "row_index": test_indices,
            "actual_is_goal": y_test.to_numpy(),
            "predicted_probability": y_proba,
            "predicted_class": y_pred
        }
    )

    predictions_dataframe.to_csv(
        PREDICTIONS_PATH,
        index=False
    )


    confusion_dataframe = pd.DataFrame(
        confusion,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"]
    )

    confusion_dataframe.to_csv(
        CONFUSION_MATRIX_PATH,
        index=True
    )


    fpr, tpr, _ = roc_curve(
        y_test,
        y_proba,
        pos_label=POSITIVE_CLASS_LABEL
    )

    figure, axis = plt.subplots(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
    )

    axis.plot(
        fpr,
        tpr,
        label=f"Logistic Regression (AUC = {test_roc_auc:.4f})"
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC Curve – Final Logistic Regression")
    axis.legend()

    figure.tight_layout()
    figure.savefig(
        ROC_CURVE_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close(figure)


    figure, axis = plt.subplots(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
    )

    CalibrationDisplay.from_predictions(
        y_test,
        y_proba,
        n_bins=CALIBRATION_N_BINS,
        strategy=CALIBRATION_STRATEGY,
        name="Logistic Regression",
        ax=axis
    )

    axis.set_title(
        "Calibration Curve – Final Logistic Regression"
    )

    figure.tight_layout()
    figure.savefig(
        CALIBRATION_CURVE_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close(figure)


    figure, axis = plt.subplots(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
    )

    axis.hist(
        y_proba[y_test.to_numpy() == 0],
        bins=20,
        alpha=0.6,
        label="No goal"
    )

    axis.hist(
        y_proba[y_test.to_numpy() == 1],
        bins=20,
        alpha=0.6,
        label="Goal"
    )

    axis.set_xlabel("Predicted probability")
    axis.set_ylabel("Number of shots")
    axis.set_title(
        "Predicted probability distribution"
    )
    axis.legend()

    figure.tight_layout()
    figure.savefig(
        PROBABILITY_HISTOGRAM_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close(figure)


    metrics = {
        "test_log_loss": float(test_log_loss),
        "test_brier_score": float(test_brier),
        "test_roc_auc": float(test_roc_auc),

        "baseline_probability": baseline_probability,
        "baseline_log_loss": float(baseline_log_loss),
        "baseline_brier_score": float(baseline_brier),

        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_goal_rate": float(y_train.mean()),
        "test_goal_rate": float(y_test.mean()),

        "minimum_predicted_probability": float(
            y_proba.min()
        ),
        "maximum_predicted_probability": float(
            y_proba.max()
        ),
        "mean_predicted_probability": float(
            y_proba.mean()
        ),

        "total_transformed_features": total_features,
        "active_features": active_features,
        "inactive_features": inactive_features,
        "active_features_ratio": float(
            active_features_ratio
        ),

        "model_iterations": int(model.n_iter_[0])
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nKońcowy model Logistic Regression")
    print("---------------------------------")
    print(f"Penalty: {LOGISTIC_PENALTY}")
    print(f"C: {LOGISTIC_C}")
    if LOGISTIC_PENALTY == "elasticnet":
        print(f"L1 ratio: {LOGISTIC_L1_RATIO}")
    print(f"Solver: {LOGISTIC_SOLVER}")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    print(f"Test LogLoss: {test_log_loss:.6f}")
    print(f"Test Brier Score: {test_brier:.6f}")
    print(f"Test ROC AUC: {test_roc_auc:.6f}")
    print()
    print(f"Baseline LogLoss: {baseline_log_loss:.6f}")
    print(f"Baseline Brier Score: {baseline_brier:.6f}")
    print()
    print(
        f"Active features: {active_features}/{total_features}"
    )
    print("Confusion matrix:")
    print(confusion)

    mlflow.log_params(
        {
            "model_type": "LogisticRegression",
            "model_stage": "final",

            "dataset": str(SHOTS_PATH),
            "target_column": TARGET_COLUMN,
            "numeric_columns": ", ".join(NUMERIC_COLUMNS),
            "binary_columns": ", ".join(BINARY_COLUMNS),
            "categorical_columns": ", ".join(
                CATEGORICAL_COLUMNS
            ),

            "final_test_size": FINAL_TEST_SIZE,
            "final_split_random_state": (
                FINAL_SPLIT_RANDOM_STATE
            ),
            "shuffle_data": SHUFFLE_DATA,

            "logistic_penalty": LOGISTIC_PENALTY,
            "logistic_c": LOGISTIC_C,
            "logistic_l1_ratio": (
                LOGISTIC_L1_RATIO
                if LOGISTIC_PENALTY == "elasticnet"
                else "None"
            ),
            "logistic_solver": LOGISTIC_SOLVER,
            "logistic_max_iter": LOGISTIC_MAX_ITER,
            "logistic_tol": LOGISTIC_TOL,
            "logistic_class_weight": (
                "None"
                if LOGISTIC_CLASS_WEIGHT is None
                else str(LOGISTIC_CLASS_WEIGHT)
            ),
            "logistic_fit_intercept": (
                LOGISTIC_FIT_INTERCEPT
            ),
            "logistic_random_state": (
                LOGISTIC_RANDOM_STATE
            ),

            "decision_threshold": DECISION_THRESHOLD,
            "calibration_n_bins": CALIBRATION_N_BINS,
            "calibration_strategy": (
                CALIBRATION_STRATEGY
            ),
            "coefficient_active_threshold": (
                COEFFICIENT_ACTIVE_THRESHOLD
            )
        }
    )

    mlflow.log_metrics(metrics)

    mlflow.log_artifacts(
        str(ARTIFACTS_DIRECTORY),
        artifact_path="evaluation"
    )

    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        input_example=X_train.head(5),
        skops_trusted_types=["sklearn.compose._column_transformer._RemainderColsList"],
)
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.base import clone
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
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


EXPERIMENT_NAME = "xg_logistic_regression_experiment"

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

# Końcowy podział train/test.
# Cross-validation jest wykonywane wyłącznie na X_train i y_train.
TEST_SIZE = 0.25
SPLIT_RANDOM_STATE = 29
STRATIFY_SPLIT = True
SHUFFLE_DATA = True

# StratifiedKFold
CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 29

SCALER_WITH_MEAN = True
SCALER_WITH_STD = True

ONE_HOT_DROP = None
ONE_HOT_HANDLE_UNKNOWN = "ignore"

# LogisticRegression
LOGISTIC_PENALTY = "elasticnet"
LOGISTIC_C = 10
LOGISTIC_SOLVER = "saga"
LOGISTIC_MAX_ITER = 5000
LOGISTIC_TOL = 1e-4
LOGISTIC_CLASS_WEIGHT = None
LOGISTIC_FIT_INTERCEPT = True
LOGISTIC_INTERCEPT_SCALING = 1.0
LOGISTIC_RANDOM_STATE = 29
LOGISTIC_WARM_START = False

# Używany wyłącznie dla penalty="elasticnet".
LOGISTIC_L1_RATIO = 0.9

# Współczynnik jest uznawany za aktywny, gdy jego wartość
# bezwzględna jest większa od tej tolerancji.
ACTIVE_COEFFICIENT_TOLERANCE = 1e-8

DECISION_THRESHOLD = 0.5
POSITIVE_CLASS_LABEL = 1

CALIBRATION_N_BINS = 10
CALIBRATION_STRATEGY = "quantile"

FIGURE_WIDTH = 8
FIGURE_HEIGHT = 6
FIGURE_DPI = 150

ARTIFACTS_DIRECTORY = Path("data/processed/logistic_regression_baseline")

RUN_NAME = (
    f"lr_penalty-{LOGISTIC_PENALTY}"
    f"_c-{LOGISTIC_C:g}"
    + (
        f"_l1ratio-{LOGISTIC_L1_RATIO:g}"
        if LOGISTIC_PENALTY == "elasticnet"
        else ""
    )
    + f"_solver-{LOGISTIC_SOLVER}"
)

CONFUSION_MATRIX_PATH = (
    ARTIFACTS_DIRECTORY / f"confusion_matrix_{RUN_NAME}.csv"
)
ROC_CURVE_PATH = ARTIFACTS_DIRECTORY / f"roc_curve_{RUN_NAME}.png"
CALIBRATION_CURVE_PATH = (
    ARTIFACTS_DIRECTORY / f"calibration_curve_{RUN_NAME}.png"
)
PROBABILITY_HISTOGRAM_PATH = (
    ARTIFACTS_DIRECTORY / f"probability_histogram_{RUN_NAME}.png"
)
METRICS_PATH = ARTIFACTS_DIRECTORY / f"metrics_{RUN_NAME}.json"
CV_RESULTS_PATH = ARTIFACTS_DIRECTORY / f"cv_results_{RUN_NAME}.csv"
FEATURE_COEFFICIENTS_PATH = (
    ARTIFACTS_DIRECTORY / f"feature_coefficients_{RUN_NAME}.csv"
)


def validate_configuration() -> None:
    supported_penalties = {None, "l1", "l2", "elasticnet"}
    supported_solvers = {
        "lbfgs",
        "liblinear",
        "newton-cg",
        "newton-cholesky",
        "sag",
        "saga"
    }

    if LOGISTIC_PENALTY not in supported_penalties:
        raise ValueError(
            f"Nieobsługiwana regularyzacja: {LOGISTIC_PENALTY}"
        )

    if LOGISTIC_SOLVER not in supported_solvers:
        raise ValueError(
            f"Nieobsługiwany solver: {LOGISTIC_SOLVER}"
        )

    if LOGISTIC_C <= 0:
        raise ValueError("LOGISTIC_C musi być większe od 0.")

    if not 0 < TEST_SIZE < 1:
        raise ValueError("TEST_SIZE musi znajdować się w przedziale (0, 1).")

    if CV_N_SPLITS < 2:
        raise ValueError("CV_N_SPLITS musi być większe lub równe 2.")

    if not 0 < DECISION_THRESHOLD < 1:
        raise ValueError(
            "DECISION_THRESHOLD musi znajdować się w przedziale (0, 1)."
        )

    if ACTIVE_COEFFICIENT_TOLERANCE < 0:
        raise ValueError(
            "ACTIVE_COEFFICIENT_TOLERANCE nie może być ujemne."
        )

    if LOGISTIC_PENALTY == "elasticnet":
        if LOGISTIC_SOLVER != "saga":
            raise ValueError(
                "Regularyzacja elasticnet wymaga solvera 'saga'."
            )

        if LOGISTIC_L1_RATIO is None:
            raise ValueError(
                "Dla penalty='elasticnet' należy ustawić LOGISTIC_L1_RATIO."
            )

        if not 0 <= LOGISTIC_L1_RATIO <= 1:
            raise ValueError(
                "LOGISTIC_L1_RATIO musi znajdować się w przedziale [0, 1]."
            )

    if LOGISTIC_PENALTY == "l1":
        if LOGISTIC_SOLVER not in {"liblinear", "saga"}:
            raise ValueError(
                "Regularyzacja l1 wymaga solvera 'liblinear' lub 'saga'."
            )

    if LOGISTIC_SOLVER == "liblinear":
        if LOGISTIC_PENALTY not in {"l1", "l2"}:
            raise ValueError(
                "Solver 'liblinear' obsługuje penalty='l1' lub penalty='l2'."
            )

    if LOGISTIC_SOLVER in {
        "lbfgs",
        "newton-cg",
        "newton-cholesky",
        "sag"
    }:
        if LOGISTIC_PENALTY not in {None, "l2"}:
            raise ValueError(
                f"Solver '{LOGISTIC_SOLVER}' obsługuje brak regularyzacji "
                "lub regularyzację l2."
            )


def value_for_mlflow(value):
    if value is None:
        return "None"

    if isinstance(value, list):
        return ", ".join(map(str, value))

    return value


def create_logistic_regression() -> LogisticRegression:
    model_parameters = {
        "penalty": LOGISTIC_PENALTY,
        "C": LOGISTIC_C,
        "solver": LOGISTIC_SOLVER,
        "max_iter": LOGISTIC_MAX_ITER,
        "tol": LOGISTIC_TOL,
        "class_weight": LOGISTIC_CLASS_WEIGHT,
        "fit_intercept": LOGISTIC_FIT_INTERCEPT,
        "intercept_scaling": LOGISTIC_INTERCEPT_SCALING,
        "random_state": LOGISTIC_RANDOM_STATE,
        "warm_start": LOGISTIC_WARM_START
    }

    if LOGISTIC_PENALTY == "elasticnet":
        model_parameters["l1_ratio"] = LOGISTIC_L1_RATIO

    return LogisticRegression(**model_parameters)


def create_pipeline() -> Pipeline:
    numeric_transformer = StandardScaler(
        with_mean=SCALER_WITH_MEAN,
        with_std=SCALER_WITH_STD
    )

    categorical_transformer = OneHotEncoder(
        drop=ONE_HOT_DROP,
        handle_unknown=ONE_HOT_HANDLE_UNKNOWN
    )

    preprocessor = ColumnTransformer(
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

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", create_logistic_regression())
        ]
    )


def get_positive_class_index(fitted_pipeline: Pipeline) -> int:
    model_classes = list(fitted_pipeline.named_steps["model"].classes_)

    if POSITIVE_CLASS_LABEL not in model_classes:
        raise ValueError(
            f"Model nie zawiera klasy pozytywnej {POSITIVE_CLASS_LABEL}. "
            f"Dostępne klasy: {model_classes}"
        )

    return model_classes.index(POSITIVE_CLASS_LABEL)


def count_active_features(fitted_pipeline: Pipeline) -> tuple[int, int, float]:
    coefficients = fitted_pipeline.named_steps["model"].coef_[0]
    active_mask = np.abs(coefficients) > ACTIVE_COEFFICIENT_TOLERANCE

    active_features = int(active_mask.sum())
    inactive_features = int((~active_mask).sum())
    active_features_ratio = float(active_features / len(coefficients))

    return active_features, inactive_features, active_features_ratio


validate_configuration()
ARTIFACTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name=RUN_NAME):
    data = pd.read_csv(SHOTS_PATH)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"W zbiorze danych nie znaleziono kolumny '{TARGET_COLUMN}'."
        )

    missing_feature_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing_feature_columns:
        raise ValueError(
            f"Brakujące kolumny wejściowe: {missing_feature_columns}"
        )

    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].copy()

    if TARGET_COLUMN in X.columns:
        raise ValueError(
            f"Przeciek danych: target '{TARGET_COLUMN}' znajduje się w cechach."
        )

    stratify_target = y if STRATIFY_SPLIT else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
        shuffle=SHUFFLE_DATA,
        stratify=stratify_target
    )

    pipeline = create_pipeline()

    cv = StratifiedKFold(
        n_splits=CV_N_SPLITS,
        shuffle=CV_SHUFFLE,
        random_state=CV_RANDOM_STATE if CV_SHUFFLE else None
    )

    cv_results = []

    for fold_number, (fold_train_indices, fold_val_indices) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):
        fold_pipeline = clone(pipeline)

        X_fold_train = X_train.iloc[fold_train_indices]
        X_fold_val = X_train.iloc[fold_val_indices]
        y_fold_train = y_train.iloc[fold_train_indices]
        y_fold_val = y_train.iloc[fold_val_indices]

        fold_pipeline.fit(X_fold_train, y_fold_train)

        fold_positive_class_index = get_positive_class_index(fold_pipeline)
        fold_y_proba = fold_pipeline.predict_proba(X_fold_val)[
            :,
            fold_positive_class_index
        ]

        fold_log_loss = log_loss(y_fold_val, fold_y_proba)
        fold_brier = brier_score_loss(y_fold_val, fold_y_proba)
        fold_roc_auc = roc_auc_score(y_fold_val, fold_y_proba)

        (
            fold_active_features,
            fold_inactive_features,
            fold_active_features_ratio
        ) = count_active_features(fold_pipeline)

        cv_results.append(
            {
                "fold": fold_number,
                "train_samples": int(len(X_fold_train)),
                "validation_samples": int(len(X_fold_val)),
                "validation_goal_rate": float(y_fold_val.mean()),
                "log_loss": float(fold_log_loss),
                "brier_score": float(fold_brier),
                "roc_auc": float(fold_roc_auc),
                "active_features": fold_active_features,
                "inactive_features": fold_inactive_features,
                "active_features_ratio": fold_active_features_ratio
            }
        )

    cv_results_dataframe = pd.DataFrame(cv_results)
    cv_results_dataframe.to_csv(CV_RESULTS_PATH, index=False)

    mean_cv_log_loss = float(cv_results_dataframe["log_loss"].mean())
    std_cv_log_loss = float(cv_results_dataframe["log_loss"].std(ddof=1))

    mean_cv_brier = float(cv_results_dataframe["brier_score"].mean())
    std_cv_brier = float(cv_results_dataframe["brier_score"].std(ddof=1))

    mean_cv_roc_auc = float(cv_results_dataframe["roc_auc"].mean())
    std_cv_roc_auc = float(cv_results_dataframe["roc_auc"].std(ddof=1))

    mean_cv_active_features = float(
        cv_results_dataframe["active_features"].mean()
    )
    std_cv_active_features = float(
        cv_results_dataframe["active_features"].std(ddof=1)
    )

    print("\nCross-validation:")
    print(
        f"LogLoss: {mean_cv_log_loss:.6f} "
        f"+/- {std_cv_log_loss:.6f}"
    )
    print(
        f"Brier Score: {mean_cv_brier:.6f} "
        f"+/- {std_cv_brier:.6f}"
    )
    print(
        f"ROC AUC: {mean_cv_roc_auc:.6f} "
        f"+/- {std_cv_roc_auc:.6f}"
    )
    print(
        f"Aktywne cechy: {mean_cv_active_features:.2f} "
        f"+/- {std_cv_active_features:.2f}"
    )

    pipeline.fit(X_train, y_train)

    positive_class_index = get_positive_class_index(pipeline)
    y_proba = pipeline.predict_proba(X_test)[:, positive_class_index]
    y_pred = (y_proba >= DECISION_THRESHOLD).astype(int)

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_proba,
        pos_label=POSITIVE_CLASS_LABEL
    )

    roc_auc = roc_auc_score(y_test, y_proba)
    loss = log_loss(y_test, y_proba)
    brier = brier_score_loss(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    (
        active_features,
        inactive_features,
        active_features_ratio
    ) = count_active_features(pipeline)

    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    fitted_model = pipeline.named_steps["model"]

    transformed_feature_names = fitted_preprocessor.get_feature_names_out()
    coefficients = fitted_model.coef_[0]
    active_mask = np.abs(coefficients) > ACTIVE_COEFFICIENT_TOLERANCE

    feature_coefficients_dataframe = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
            "is_active": active_mask
        }
    ).sort_values(
        by="absolute_coefficient",
        ascending=False
    )

    feature_coefficients_dataframe.to_csv(
        FEATURE_COEFFICIENTS_PATH,
        index=False
    )

    metrics = {
        # Cross-validation
        "mean_cv_log_loss": mean_cv_log_loss,
        "std_cv_log_loss": std_cv_log_loss,
        "mean_cv_brier": mean_cv_brier,
        "std_cv_brier": std_cv_brier,
        "mean_cv_roc_auc": mean_cv_roc_auc,
        "std_cv_roc_auc": std_cv_roc_auc,
        "mean_cv_active_features": mean_cv_active_features,
        "std_cv_active_features": std_cv_active_features,

        # Końcowy test
        "test_roc_auc": float(roc_auc),
        "test_log_loss": float(loss),
        "test_brier_score": float(brier),

        # Aktywne cechy końcowego modelu
        "active_features": active_features,
        "inactive_features": inactive_features,
        "active_features_ratio": active_features_ratio,
        "total_transformed_features": int(len(coefficients)),

        "decision_threshold": float(DECISION_THRESHOLD),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "number_of_numeric_features": int(len(NUMERIC_COLUMNS)),
        "number_of_binary_features": int(len(BINARY_COLUMNS)),
        "number_of_categorical_features": int(len(CATEGORICAL_COLUMNS)),
        "train_goal_rate": float(y_train.mean()),
        "test_goal_rate": float(y_test.mean())
    }

    print("\nKońcowy zbiór testowy:")
    print(f"ROC AUC: {roc_auc:.6f}")
    print(f"LogLoss: {loss:.6f}")
    print(f"Brier Score: {brier:.6f}")
    print(f"Aktywne cechy: {active_features}/{len(coefficients)}")
    print("Confusion matrix:")
    print(cm)

    experiment_parameters = {
        "model_type": "LogisticRegression",
        "dataset": str(SHOTS_PATH),
        "target_column": TARGET_COLUMN,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "binary_columns": BINARY_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,

        "test_size": TEST_SIZE,
        "split_random_state": SPLIT_RANDOM_STATE,
        "stratify_split": STRATIFY_SPLIT,
        "shuffle_data": SHUFFLE_DATA,

        "cv_type": "StratifiedKFold",
        "cv_n_splits": CV_N_SPLITS,
        "cv_shuffle": CV_SHUFFLE,
        "cv_random_state": CV_RANDOM_STATE,

        "scaler": "StandardScaler",
        "scaler_with_mean": SCALER_WITH_MEAN,
        "scaler_with_std": SCALER_WITH_STD,

        "encoder": "OneHotEncoder",
        "one_hot_drop": ONE_HOT_DROP,
        "one_hot_handle_unknown": ONE_HOT_HANDLE_UNKNOWN,

        "logistic_penalty": LOGISTIC_PENALTY,
        "logistic_c": LOGISTIC_C,
        "logistic_solver": LOGISTIC_SOLVER,
        "logistic_max_iter": LOGISTIC_MAX_ITER,
        "logistic_tol": LOGISTIC_TOL,
        "logistic_class_weight": LOGISTIC_CLASS_WEIGHT,
        "logistic_fit_intercept": LOGISTIC_FIT_INTERCEPT,
        "logistic_intercept_scaling": LOGISTIC_INTERCEPT_SCALING,
        "logistic_random_state": LOGISTIC_RANDOM_STATE,
        "logistic_warm_start": LOGISTIC_WARM_START,
        "logistic_l1_ratio": LOGISTIC_L1_RATIO,

        "active_coefficient_tolerance": ACTIVE_COEFFICIENT_TOLERANCE,
        "decision_threshold": DECISION_THRESHOLD,
        "positive_class_label": POSITIVE_CLASS_LABEL,

        "calibration_n_bins": CALIBRATION_N_BINS,
        "calibration_strategy": CALIBRATION_STRATEGY
    }

    mlflow.log_params(
        {
            name: value_for_mlflow(value)
            for name, value in experiment_parameters.items()
        }
    )

    mlflow.log_metrics(
        {
            # Cross-validation — te wartości wpisuj do tabeli porównawczej.
            "mean_cv_log_loss": mean_cv_log_loss,
            "std_cv_log_loss": std_cv_log_loss,
            "mean_cv_brier": mean_cv_brier,
            "std_cv_brier": std_cv_brier,
            "mean_cv_roc_auc": mean_cv_roc_auc,
            "std_cv_roc_auc": std_cv_roc_auc,
            "mean_cv_active_features": mean_cv_active_features,
            "std_cv_active_features": std_cv_active_features,

            # Końcowy test — nie używaj do strojenia C.
            "test_roc_auc": roc_auc,
            "test_log_loss": loss,
            "test_brier_score": brier,

            # Aktywne cechy modelu dopasowanego do całego X_train.
            "active_features": active_features,
            "inactive_features": inactive_features,
            "active_features_ratio": active_features_ratio,
            "total_transformed_features": len(coefficients),

            "train_goal_rate": y_train.mean(),
            "test_goal_rate": y_test.mean()
        }
    )

    confusion_matrix_dataframe = pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"]
    )

    confusion_matrix_dataframe.to_csv(
        CONFUSION_MATRIX_PATH,
        index=True
    )

    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC Curve (AUC = {roc_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Logistic Regression")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        ROC_CURVE_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close()

    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    CalibrationDisplay.from_predictions(
        y_test,
        y_proba,
        n_bins=CALIBRATION_N_BINS,
        strategy=CALIBRATION_STRATEGY,
        name="Logistic Regression"
    )

    plt.title("Calibration Curve – Logistic Regression")
    plt.tight_layout()

    plt.savefig(
        CALIBRATION_CURVE_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close()

    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    plt.hist(
        y_proba[y_test.to_numpy() == 0],
        bins=20,
        alpha=0.6,
        label="No goal"
    )

    plt.hist(
        y_proba[y_test.to_numpy() == 1],
        bins=20,
        alpha=0.6,
        label="Goal"
    )

    plt.xlabel("Predicted probability")
    plt.ylabel("Number of shots")
    plt.title("Predicted probability distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PROBABILITY_HISTOGRAM_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close()

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    mlflow.log_artifact(str(CONFUSION_MATRIX_PATH))
    mlflow.log_artifact(str(ROC_CURVE_PATH))
    mlflow.log_artifact(str(CALIBRATION_CURVE_PATH))
    mlflow.log_artifact(str(PROBABILITY_HISTOGRAM_PATH))
    mlflow.log_artifact(str(METRICS_PATH))
    mlflow.log_artifact(str(CV_RESULTS_PATH))
    mlflow.log_artifact(str(FEATURE_COEFFICIENTS_PATH))

    mlflow.sklearn.log_model(
        sk_model=pipeline,
        artifact_path="model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
        skops_trusted_types=[
            "sklearn.compose._column_transformer._RemainderColsList"
        ]
    )
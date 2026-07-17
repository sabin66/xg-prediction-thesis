from pathlib import Path
import json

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

TEST_SIZE = 0.25
SPLIT_RANDOM_STATE = 29
STRATIFY_SPLIT = True
SHUFFLE_DATA = True

SCALER_WITH_MEAN = True
SCALER_WITH_STD = True

ONE_HOT_DROP = None
ONE_HOT_HANDLE_UNKNOWN = "ignore"

LOGISTIC_PENALTY = "elasticnet"
LOGISTIC_C = 100.0
LOGISTIC_SOLVER = "saga"
LOGISTIC_MAX_ITER = 5000
LOGISTIC_TOL = 1e-4
LOGISTIC_CLASS_WEIGHT = None
LOGISTIC_FIT_INTERCEPT = True
LOGISTIC_INTERCEPT_SCALING = 1.0
LOGISTIC_RANDOM_STATE = 29
LOGISTIC_WARM_START = False

# Parametr używany wyłącznie dla penalty="elasticnet".
LOGISTIC_L1_RATIO = 0.5

DECISION_THRESHOLD = 0.5
POSITIVE_CLASS_LABEL = 1

CALIBRATION_N_BINS = 10
CALIBRATION_STRATEGY = 'quantile'

FIGURE_WIDTH = 8
FIGURE_HEIGHT = 6
FIGURE_DPI = 150

ARTIFACTS_DIRECTORY = Path("data/processed/logistic_regression_baseline")

RUN_NAME = (
    f"lr_penalty-{LOGISTIC_PENALTY}"
    f"_c-{LOGISTIC_C:g}"
    f"_solver-{LOGISTIC_SOLVER}"
)

CONFUSION_MATRIX_PATH = (ARTIFACTS_DIRECTORY / f"confusion_matrix_{RUN_NAME}.csv")
ROC_CURVE_PATH = ARTIFACTS_DIRECTORY / f"roc_curve_{RUN_NAME}.png"
CALIBRATION_CURVE_PATH = ARTIFACTS_DIRECTORY / f"calibration_curve_{RUN_NAME}.png"
METRICS_PATH = ARTIFACTS_DIRECTORY / f"metrics_{RUN_NAME}.json"


def validate_configuration():
    supported_penalties = {None,'l1','l2','elasticnet'}
    supported_solvers = {
        "lbfgs",
        "liblinear",
        "newton-cg",
        "newton-cholesky",
        "sag",
        "saga"
    }

    if LOGISTIC_PENALTY not in supported_penalties:
        raise ValueError( f"Nieobsługiwana regularyzacja: {LOGISTIC_PENALTY}")
    
    if LOGISTIC_SOLVER not in supported_solvers:
        raise ValueError(
            f"Nieobsługiwany solver: {LOGISTIC_SOLVER}"
        )

    if LOGISTIC_C <= 0:
        raise ValueError("LOGISTIC_C musi być większe od 0.")

    if not 0 < TEST_SIZE < 1:
        raise ValueError("TEST_SIZE musi znajdować się w przedziale (0, 1).")

    if not 0 < DECISION_THRESHOLD < 1:
        raise ValueError(
            "DECISION_THRESHOLD musi znajdować się w przedziale (0, 1)."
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
            raise ValueError(f"Solver '{LOGISTIC_SOLVER}' obsługuje głównie brak regularyzacji lub regularyzację l2.")
        
def value_for_mlflow(value):
    if value is None:
        return "None"

    if isinstance(value,list):
        return ", ".join(map(str,value))
    
    return value

def create_logistic_regression():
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

validate_configuration()
ARTIFACTS_DIRECTORY.mkdir(parents=True,exist_ok=True)

mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name=RUN_NAME):

    data = pd.read_csv(SHOTS_PATH)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"W zbiorze danych nie znaleziono kolumny '{TARGET_COLUMN}'.")
    
    missing_categorical_columns = [
        column
        for column in CATEGORICAL_COLUMNS
        if column not in data.columns
    ]

    if missing_categorical_columns:
        raise ValueError("Brakujące kolumny kategoryczne: f{missing_categorical_columns}")
    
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

    stratify_target = y if STRATIFY_SPLIT else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
        shuffle=SHUFFLE_DATA,
        stratify=stratify_target
    )

    numeric_transformer = StandardScaler(with_mean=SCALER_WITH_MEAN,with_std=SCALER_WITH_STD)

    categorical_transformer = OneHotEncoder(drop=ONE_HOT_DROP,handle_unknown=ONE_HOT_HANDLE_UNKNOWN)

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

    if TARGET_COLUMN in X.columns:
        raise ValueError(
            f"Przeciek danych: target '{TARGET_COLUMN}' znajduje się w cechach."
        )

    logistic_regression = create_logistic_regression()

    pipeline = Pipeline(steps=[("preprocessor",preprocessor),("model",logistic_regression)])
    pipeline.fit(X_train,y_train)

    model_classes = list(pipeline.named_steps["model"].classes_)

    if POSITIVE_CLASS_LABEL not in model_classes:
        raise ValueError(
            f"Model nie zawiera klasy pozytywnej "
            f"{POSITIVE_CLASS_LABEL}. Dostępne klasy: {model_classes}"
        )
    
    positive_class_index = model_classes.index(POSITIVE_CLASS_LABEL)
    
    y_proba = pipeline.predict_proba(X_test)[:,positive_class_index]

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

    metrics = {
        "roc_auc": float(roc_auc),
        "log_loss": float(loss),
        "brier_score": float(brier),
        "decision_threshold": float(DECISION_THRESHOLD),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "number_of_numeric_features": int(len(NUMERIC_COLUMNS)),
        "number_of_binary_features": int(len(BINARY_COLUMNS)),
        "number_of_categorical_features": int(len(CATEGORICAL_COLUMNS)),
        "train_goal_rate": float(y_train.mean()),
        "test_goal_rate": float(y_test.mean())
    }

    print(f"ROC AUC: {roc_auc:.6f}")
    print(f"LogLoss: {loss:.6f}")
    print(f"Brier Score: {brier:.6f}")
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

        "decision_threshold": DECISION_THRESHOLD,
        "positive_class_label": POSITIVE_CLASS_LABEL,

        "calibration_n_bins": CALIBRATION_N_BINS,
        "calibration_strategy": CALIBRATION_STRATEGY
    }

    mlflow.log_params({
        name:value_for_mlflow(value)
        for name, value in experiment_parameters.items()
    })

    mlflow.log_metrics({
        "roc_auc": roc_auc,
        "log_loss": loss,
        "brier_score": brier,
        "train_goal_rate": y_train.mean(),
        "test_goal_rate": y_test.mean()
    })

    confusion_matrix_dataframe = pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"]
    )

    confusion_matrix_dataframe.to_csv(
        CONFUSION_MATRIX_PATH,
        index=True
    )

    plt.figure(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
    )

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

    with open(METRICS_PATH,"w",encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
    )
        
    mlflow.log_artifact(str(CONFUSION_MATRIX_PATH))
    mlflow.log_artifact(str(ROC_CURVE_PATH))
    mlflow.log_artifact(str(CALIBRATION_CURVE_PATH))
    mlflow.log_artifact(str(METRICS_PATH))

    mlflow.sklearn.log_model(
        sk_model=pipeline,
        artifact_path="model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
        skops_trusted_types=["sklearn.compose._column_transformer._RemainderColsList"]
    )

    PROBABILITY_HISTOGRAM_PATH = (
    ARTIFACTS_DIRECTORY / f"probability_histogram_{RUN_NAME}.png"
    )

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

    mlflow.log_artifact(str(PROBABILITY_HISTOGRAM_PATH))
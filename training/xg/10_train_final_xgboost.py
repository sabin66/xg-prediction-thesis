from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    brier_score_loss,
    log_loss
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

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

# Ten sam końcowy podział co w 07_train_final_logistic_regression.py.
FINAL_TEST_SIZE = 0.25
FINAL_SPLIT_RANDOM_STATE = 101
SHUFFLE_DATA = True

ONE_HOT_DROP = None
ONE_HOT_HANDLE_UNKNOWN = "ignore"

# Najlepsza konfiguracja wybrana na podstawie walidacji krzyżowej
# (09_xgboost_search.py). Liczba drzew jest stała — mediana
# najlepszych liczb drzew z early stoppingu w CV. Końcowy model
# nie używa early stoppingu, aby zbiór testowy pozostał nietknięty.
XGB_N_ESTIMATORS = 272
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 2
XGB_MIN_CHILD_WEIGHT = 5.0
XGB_GAMMA = 0.0
XGB_SUBSAMPLE = 0.7
XGB_COLSAMPLE_BYTREE = 0.7
XGB_REG_ALPHA = 0.1
XGB_REG_LAMBDA = 1.0
XGB_MAX_DELTA_STEP = 0
XGB_SCALE_POS_WEIGHT = 1.0
XGB_TREE_METHOD = "hist"
XGB_OBJECTIVE = "binary:logistic"
XGB_EVAL_METRIC = "logloss"
XGB_IMPORTANCE_TYPE = "gain"
XGB_N_JOBS = -1
XGB_RANDOM_STATE = 29

DECISION_THRESHOLD = 0.5
POSITIVE_CLASS_LABEL = 1

# Cecha jest uznawana za aktywną,
# gdy jej ważność przekracza ten próg.
IMPORTANCE_ACTIVE_THRESHOLD = 0.0

CALIBRATION_N_BINS = 10
CALIBRATION_STRATEGY = "quantile"

FIGURE_WIDTH = 8
FIGURE_HEIGHT = 6
FIGURE_DPI = 150

# Porównanie z końcowym modelem Logistic Regression na tych samych
# obserwacjach testowych (wymaga wcześniejszego uruchomienia skryptu 07).
LOGISTIC_REGRESSION_DIRECTORY = Path(
    "data/processed/final_logistic_regression"
)
LOGISTIC_REGRESSION_PREDICTIONS_PATH = (
    LOGISTIC_REGRESSION_DIRECTORY / "test_predictions.csv"
)
LOGISTIC_REGRESSION_SPLIT_INDICES_PATH = (
    LOGISTIC_REGRESSION_DIRECTORY / "final_split_indices.csv"
)

# Paired bootstrap różnicy metryk XGBoost - Logistic Regression.
BOOTSTRAP_N_RESAMPLES = 2000
BOOTSTRAP_RANDOM_STATE = 29
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95

RUN_NAME = (
    f"final_xgb"
    f"_nest-{XGB_N_ESTIMATORS}"
    f"_lr-{XGB_LEARNING_RATE:g}"
    f"_depth-{XGB_MAX_DEPTH}"
    f"_mcw-{XGB_MIN_CHILD_WEIGHT:g}"
    f"_split-{FINAL_SPLIT_RANDOM_STATE}"
)

ARTIFACTS_DIRECTORY = Path(
    "data/processed/final_xgboost"
)

METRICS_PATH = ARTIFACTS_DIRECTORY / "metrics.json"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIRECTORY / "confusion_matrix.csv"
ROC_CURVE_PATH = ARTIFACTS_DIRECTORY / "roc_curve.png"
CALIBRATION_CURVE_PATH = ARTIFACTS_DIRECTORY / "calibration_curve.png"
PROBABILITY_HISTOGRAM_PATH = (
    ARTIFACTS_DIRECTORY / "probability_histogram.png"
)
IMPORTANCES_PATH = ARTIFACTS_DIRECTORY / "feature_importances.csv"
PREDICTIONS_PATH = ARTIFACTS_DIRECTORY / "test_predictions.csv"
SPLIT_INDICES_PATH = ARTIFACTS_DIRECTORY / "final_split_indices.csv"
COMPARISON_PATH = (
    ARTIFACTS_DIRECTORY / "comparison_with_logistic_regression.json"
)
COMPARISON_ROC_CURVE_PATH = (
    ARTIFACTS_DIRECTORY / "roc_curve_comparison.png"
)
COMPARISON_CALIBRATION_CURVE_PATH = (
    ARTIFACTS_DIRECTORY / "calibration_curve_comparison.png"
)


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
    categorical_transformer = OneHotEncoder(
        drop=ONE_HOT_DROP,
        handle_unknown=ONE_HOT_HANDLE_UNKNOWN
    )

    # Modele drzewiaste nie wymagają skalowania cech numerycznych.
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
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
    model = XGBClassifier(
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=XGB_LEARNING_RATE,
        max_depth=XGB_MAX_DEPTH,
        min_child_weight=XGB_MIN_CHILD_WEIGHT,
        gamma=XGB_GAMMA,
        subsample=XGB_SUBSAMPLE,
        colsample_bytree=XGB_COLSAMPLE_BYTREE,
        reg_alpha=XGB_REG_ALPHA,
        reg_lambda=XGB_REG_LAMBDA,
        max_delta_step=XGB_MAX_DELTA_STEP,
        scale_pos_weight=XGB_SCALE_POS_WEIGHT,
        tree_method=XGB_TREE_METHOD,
        objective=XGB_OBJECTIVE,
        eval_metric=XGB_EVAL_METRIC,
        importance_type=XGB_IMPORTANCE_TYPE,
        n_jobs=XGB_N_JOBS,
        random_state=XGB_RANDOM_STATE
    )

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ]
    )


def paired_bootstrap(
    y_true: np.ndarray,
    proba_xgb: np.ndarray,
    proba_lr: np.ndarray
) -> dict:
    """Przedział ufności różnicy metryk (XGBoost - LR) na tych samych
    obserwacjach. Ujemna różnica LogLoss/Brier oznacza przewagę XGBoost."""
    random_generator = np.random.default_rng(BOOTSTRAP_RANDOM_STATE)
    n_samples = len(y_true)

    differences = {
        "log_loss": [],
        "brier_score": [],
        "roc_auc": []
    }

    for _ in range(BOOTSTRAP_N_RESAMPLES):
        sample = random_generator.integers(0, n_samples, n_samples)
        y_sample = y_true[sample]

        # AUC wymaga obu klas w próbie.
        if y_sample.min() == y_sample.max():
            continue

        differences["log_loss"].append(
            log_loss(y_sample, proba_xgb[sample], labels=[0, 1])
            - log_loss(y_sample, proba_lr[sample], labels=[0, 1])
        )
        differences["brier_score"].append(
            brier_score_loss(y_sample, proba_xgb[sample])
            - brier_score_loss(y_sample, proba_lr[sample])
        )
        differences["roc_auc"].append(
            roc_auc_score(y_sample, proba_xgb[sample])
            - roc_auc_score(y_sample, proba_lr[sample])
        )

    alpha = 1 - BOOTSTRAP_CONFIDENCE_LEVEL
    results = {}

    for metric_name, values in differences.items():
        values = np.asarray(values)

        # Odsetek prób, w których XGBoost jest lepszy.
        if metric_name == "roc_auc":
            probability_xgb_better = float((values > 0).mean())
        else:
            probability_xgb_better = float((values < 0).mean())

        results[metric_name] = {
            "mean_difference": float(values.mean()),
            "ci_lower": float(np.quantile(values, alpha / 2)),
            "ci_upper": float(np.quantile(values, 1 - alpha / 2)),
            "probability_xgb_better": probability_xgb_better
        }

    return results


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

# Kontrola, czy podział jest identyczny z podziałem Logistic Regression.
if LOGISTIC_REGRESSION_SPLIT_INDICES_PATH.exists():
    logistic_split_indices = pd.read_csv(
        LOGISTIC_REGRESSION_SPLIT_INDICES_PATH
    )

    if not split_indices.equals(logistic_split_indices):
        raise ValueError(
            "Podział train/test różni się od podziału końcowego modelu "
            "Logistic Regression. Sprawdź FINAL_SPLIT_RANDOM_STATE "
            "oraz czy oba modele używają tej samej wersji danych."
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

    y_train_proba = pipeline.predict_proba(X_train)[
        :,
        positive_class_index
    ]
    train_log_loss = log_loss(y_train, y_train_proba)

    test_roc_auc = roc_auc_score(y_test, y_proba)
    test_log_loss = log_loss(y_test, y_proba)
    test_brier = brier_score_loss(y_test, y_proba)

    confusion = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    # Naiwny baseline: każdy strzał dostaje prawdopodobieństwo
    # równe częstości goli w zbiorze treningowym.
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

    importances = model.feature_importances_

    if len(feature_names) != len(importances):
        raise ValueError(
            "Liczba nazw cech nie zgadza się z liczbą "
            "ważności cech modelu."
        )

    importances_dataframe = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
            "importance_type": XGB_IMPORTANCE_TYPE
        }
    )

    importances_dataframe["is_active"] = (
        importances_dataframe["importance"]
        > IMPORTANCE_ACTIVE_THRESHOLD
    )

    importances_dataframe = importances_dataframe.sort_values(
        by="importance",
        ascending=False
    )

    total_features = int(len(importances_dataframe))
    active_features = int(
        importances_dataframe["is_active"].sum()
    )
    inactive_features = total_features - active_features
    active_features_ratio = (
        active_features / total_features
        if total_features > 0
        else 0.0
    )

    importances_dataframe.to_csv(
        IMPORTANCES_PATH,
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
        label=f"XGBoost (AUC = {test_roc_auc:.4f})"
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC Curve – Final XGBoost")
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
        name="XGBoost",
        ax=axis
    )

    axis.set_title(
        "Calibration Curve – Final XGBoost"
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

        "train_log_loss": float(train_log_loss),
        "train_test_log_loss_gap": float(test_log_loss - train_log_loss),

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

        "model_n_estimators": int(XGB_N_ESTIMATORS)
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

    print("\nKońcowy model XGBoost")
    print("---------------------")
    print(f"n_estimators: {XGB_N_ESTIMATORS}")
    print(f"learning_rate: {XGB_LEARNING_RATE}")
    print(f"max_depth: {XGB_MAX_DEPTH}")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    print(f"Train LogLoss: {train_log_loss:.6f}")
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


    # Porównanie z Logistic Regression na identycznych obserwacjach.
    comparison_metrics = {}

    if LOGISTIC_REGRESSION_PREDICTIONS_PATH.exists():
        logistic_predictions = pd.read_csv(
            LOGISTIC_REGRESSION_PREDICTIONS_PATH
        )

        comparison_dataframe = predictions_dataframe.merge(
            logistic_predictions[["row_index", "predicted_probability"]],
            on="row_index",
            how="inner",
            suffixes=("_xgb", "_lr"),
            validate="one_to_one"
        )

        if len(comparison_dataframe) != len(predictions_dataframe):
            raise ValueError(
                "Predykcje Logistic Regression nie pokrywają całego "
                "zbioru testowego. Uruchom ponownie skrypt 07."
            )

        y_comparison = comparison_dataframe["actual_is_goal"].to_numpy()
        proba_xgb = comparison_dataframe[
            "predicted_probability_xgb"
        ].to_numpy()
        proba_lr = comparison_dataframe[
            "predicted_probability_lr"
        ].to_numpy()

        lr_log_loss = log_loss(y_comparison, proba_lr)
        lr_brier = brier_score_loss(y_comparison, proba_lr)
        lr_roc_auc = roc_auc_score(y_comparison, proba_lr)

        bootstrap_results = paired_bootstrap(
            y_comparison,
            proba_xgb,
            proba_lr
        )

        comparison = {
            "logistic_regression": {
                "test_log_loss": float(lr_log_loss),
                "test_brier_score": float(lr_brier),
                "test_roc_auc": float(lr_roc_auc)
            },
            "xgboost": {
                "test_log_loss": float(test_log_loss),
                "test_brier_score": float(test_brier),
                "test_roc_auc": float(test_roc_auc)
            },
            "paired_bootstrap_xgb_minus_lr": bootstrap_results,
            "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
            "bootstrap_confidence_level": BOOTSTRAP_CONFIDENCE_LEVEL,
            "correlation_of_predictions": float(
                np.corrcoef(proba_xgb, proba_lr)[0, 1]
            )
        }

        with open(
            COMPARISON_PATH,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                comparison,
                file,
                indent=4,
                ensure_ascii=False
            )

        for metric_name, result in bootstrap_results.items():
            comparison_metrics[
                f"diff_vs_lr_{metric_name}"
            ] = result["mean_difference"]
            comparison_metrics[
                f"diff_vs_lr_{metric_name}_ci_lower"
            ] = result["ci_lower"]
            comparison_metrics[
                f"diff_vs_lr_{metric_name}_ci_upper"
            ] = result["ci_upper"]

        confidence_percent = int(BOOTSTRAP_CONFIDENCE_LEVEL * 100)

        print("\nPorównanie z Logistic Regression (ten sam zbiór testowy)")
        print("--------------------------------------------------------")
        print(f"{'':12}{'LR':>12}{'XGBoost':>12}")
        print(f"{'LogLoss':12}{lr_log_loss:12.6f}{test_log_loss:12.6f}")
        print(f"{'Brier':12}{lr_brier:12.6f}{test_brier:12.6f}")
        print(f"{'ROC AUC':12}{lr_roc_auc:12.6f}{test_roc_auc:12.6f}")
        print(
            f"\nPaired bootstrap (XGBoost - LR), "
            f"{BOOTSTRAP_N_RESAMPLES} prób, CI {confidence_percent}%:"
        )

        for metric_name, result in bootstrap_results.items():
            print(
                f"{metric_name:12}"
                f"{result['mean_difference']:+.6f} "
                f"[{result['ci_lower']:+.6f}, {result['ci_upper']:+.6f}] "
                f"P(XGB lepszy)={result['probability_xgb_better']:.3f}"
            )

        # Wspólne wykresy obu modeli.
        lr_fpr, lr_tpr, _ = roc_curve(
            y_comparison,
            proba_lr,
            pos_label=POSITIVE_CLASS_LABEL
        )
        xgb_fpr, xgb_tpr, _ = roc_curve(
            y_comparison,
            proba_xgb,
            pos_label=POSITIVE_CLASS_LABEL
        )

        figure, axis = plt.subplots(
            figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
        )

        axis.plot(
            lr_fpr,
            lr_tpr,
            label=f"Logistic Regression (AUC = {lr_roc_auc:.4f})"
        )
        axis.plot(
            xgb_fpr,
            xgb_tpr,
            label=f"XGBoost (AUC = {test_roc_auc:.4f})"
        )
        axis.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random classifier"
        )

        axis.set_xlabel("False Positive Rate")
        axis.set_ylabel("True Positive Rate")
        axis.set_title("ROC Curve – Logistic Regression vs XGBoost")
        axis.legend()

        figure.tight_layout()
        figure.savefig(
            COMPARISON_ROC_CURVE_PATH,
            dpi=FIGURE_DPI,
            bbox_inches="tight"
        )
        plt.close(figure)

        figure, axis = plt.subplots(
            figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
        )

        CalibrationDisplay.from_predictions(
            y_comparison,
            proba_lr,
            n_bins=CALIBRATION_N_BINS,
            strategy=CALIBRATION_STRATEGY,
            name="Logistic Regression",
            ax=axis
        )
        CalibrationDisplay.from_predictions(
            y_comparison,
            proba_xgb,
            n_bins=CALIBRATION_N_BINS,
            strategy=CALIBRATION_STRATEGY,
            name="XGBoost",
            ax=axis
        )

        axis.set_title(
            "Calibration Curve – Logistic Regression vs XGBoost"
        )

        figure.tight_layout()
        figure.savefig(
            COMPARISON_CALIBRATION_CURVE_PATH,
            dpi=FIGURE_DPI,
            bbox_inches="tight"
        )
        plt.close(figure)
    else:
        print(
            f"\nBrak pliku {LOGISTIC_REGRESSION_PREDICTIONS_PATH} — "
            "pominięto porównanie z Logistic Regression."
        )

    mlflow.log_params(
        {
            "model_type": "XGBClassifier",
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

            "xgb_n_estimators": XGB_N_ESTIMATORS,
            "xgb_learning_rate": XGB_LEARNING_RATE,
            "xgb_max_depth": XGB_MAX_DEPTH,
            "xgb_min_child_weight": XGB_MIN_CHILD_WEIGHT,
            "xgb_gamma": XGB_GAMMA,
            "xgb_subsample": XGB_SUBSAMPLE,
            "xgb_colsample_bytree": XGB_COLSAMPLE_BYTREE,
            "xgb_reg_alpha": XGB_REG_ALPHA,
            "xgb_reg_lambda": XGB_REG_LAMBDA,
            "xgb_max_delta_step": XGB_MAX_DELTA_STEP,
            "xgb_scale_pos_weight": XGB_SCALE_POS_WEIGHT,
            "xgb_tree_method": XGB_TREE_METHOD,
            "xgb_objective": XGB_OBJECTIVE,
            "xgb_importance_type": XGB_IMPORTANCE_TYPE,
            "xgb_random_state": XGB_RANDOM_STATE,

            "decision_threshold": DECISION_THRESHOLD,
            "calibration_n_bins": CALIBRATION_N_BINS,
            "calibration_strategy": (
                CALIBRATION_STRATEGY
            ),
            "importance_active_threshold": (
                IMPORTANCE_ACTIVE_THRESHOLD
            )
        }
    )

    mlflow.log_metrics({**metrics, **comparison_metrics})

    mlflow.log_artifacts(
        str(ARTIFACTS_DIRECTORY),
        artifact_path="evaluation"
    )

    # SKOPS nie obsługuje obiektów XGBoost bez ręcznego zaufania wielu typom,
    # dlatego pipeline jest zapisywany w formacie cloudpickle.
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        input_example=X_train.head(5),
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
    )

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
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


EXPERIMENT_NAME = "xg_xgboost_experiment"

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

CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 29

# Modele drzewiaste nie wymagają skalowania cech numerycznych,
# dlatego cechy numeryczne i binarne są przekazywane bez zmian.
ONE_HOT_DROP = None
ONE_HOT_HANDLE_UNKNOWN = "ignore"

# Early stopping
# Gdy włączone, XGB_N_ESTIMATORS jest górnym limitem liczby drzew.
# W każdym foldzie z części treningowej wydzielany jest osobny zbiór
# do early stoppingu, więc fold walidacyjny pozostaje nietknięty.
# Końcowy model (cały X_train) używa mediany najlepszych liczb drzew z foldów.
EARLY_STOPPING_ENABLED = True
EARLY_STOPPING_ROUNDS = 50
EARLY_STOPPING_VALIDATION_SIZE = 0.1
EARLY_STOPPING_RANDOM_STATE = 29

# XGBClassifier
XGB_N_ESTIMATORS = 2000
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 4
XGB_MIN_CHILD_WEIGHT = 1.0
XGB_GAMMA = 0.0
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_REG_ALPHA = 0.0
XGB_REG_LAMBDA = 1.0
XGB_MAX_DELTA_STEP = 0
# Dla xG zalecane jest 1.0 — inna wartość psuje kalibrację prawdopodobieństw.
XGB_SCALE_POS_WEIGHT = 1.0
XGB_TREE_METHOD = "hist"
XGB_OBJECTIVE = "binary:logistic"
XGB_EVAL_METRIC = "logloss"
XGB_N_JOBS = -1
XGB_RANDOM_STATE = 29

# Typ ważności cech zwracany przez feature_importances_:
# "gain", "weight", "cover", "total_gain", "total_cover".
XGB_IMPORTANCE_TYPE = "gain"

# Cecha jest uznawana za aktywną, gdy jej ważność
# jest większa od tej tolerancji (czyli była użyta w podziałach drzew).
ACTIVE_IMPORTANCE_TOLERANCE = 0.0

DECISION_THRESHOLD = 0.5
POSITIVE_CLASS_LABEL = 1

CALIBRATION_N_BINS = 10
CALIBRATION_STRATEGY = "quantile"

FIGURE_WIDTH = 8
FIGURE_HEIGHT = 6
FIGURE_DPI = 150

ARTIFACTS_DIRECTORY = Path("data/processed/xgboost_baseline")

RUN_NAME = (
    f"xgb_nest-{XGB_N_ESTIMATORS}"
    + ("es" if EARLY_STOPPING_ENABLED else "")
    + f"_lr-{XGB_LEARNING_RATE:g}"
    f"_depth-{XGB_MAX_DEPTH}"
    f"_mcw-{XGB_MIN_CHILD_WEIGHT:g}"
    f"_sub-{XGB_SUBSAMPLE:g}"
    f"_col-{XGB_COLSAMPLE_BYTREE:g}"
    f"_alpha-{XGB_REG_ALPHA:g}"
    f"_lambda-{XGB_REG_LAMBDA:g}"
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
FEATURE_IMPORTANCES_PATH = (
    ARTIFACTS_DIRECTORY / f"feature_importances_{RUN_NAME}.csv"
)


def validate_configuration() -> None:
    supported_tree_methods = {"auto", "exact", "approx", "hist"}
    supported_importance_types = {
        "gain",
        "weight",
        "cover",
        "total_gain",
        "total_cover"
    }

    if XGB_TREE_METHOD not in supported_tree_methods:
        raise ValueError(
            f"Nieobsługiwana metoda budowy drzew: {XGB_TREE_METHOD}"
        )

    if XGB_IMPORTANCE_TYPE not in supported_importance_types:
        raise ValueError(
            f"Nieobsługiwany typ ważności cech: {XGB_IMPORTANCE_TYPE}"
        )

    if XGB_N_ESTIMATORS < 1:
        raise ValueError("XGB_N_ESTIMATORS musi być większe lub równe 1.")

    if not 0 < XGB_LEARNING_RATE <= 1:
        raise ValueError(
            "XGB_LEARNING_RATE musi znajdować się w przedziale (0, 1]."
        )

    if XGB_MAX_DEPTH < 0:
        raise ValueError("XGB_MAX_DEPTH nie może być ujemne.")

    if XGB_MIN_CHILD_WEIGHT < 0:
        raise ValueError("XGB_MIN_CHILD_WEIGHT nie może być ujemne.")

    if XGB_GAMMA < 0:
        raise ValueError("XGB_GAMMA nie może być ujemne.")

    if not 0 < XGB_SUBSAMPLE <= 1:
        raise ValueError(
            "XGB_SUBSAMPLE musi znajdować się w przedziale (0, 1]."
        )

    if not 0 < XGB_COLSAMPLE_BYTREE <= 1:
        raise ValueError(
            "XGB_COLSAMPLE_BYTREE musi znajdować się w przedziale (0, 1]."
        )

    if XGB_REG_ALPHA < 0 or XGB_REG_LAMBDA < 0:
        raise ValueError(
            "XGB_REG_ALPHA oraz XGB_REG_LAMBDA nie mogą być ujemne."
        )

    if XGB_MAX_DELTA_STEP < 0:
        raise ValueError("XGB_MAX_DELTA_STEP nie może być ujemne.")

    if XGB_SCALE_POS_WEIGHT <= 0:
        raise ValueError("XGB_SCALE_POS_WEIGHT musi być większe od 0.")

    if not 0 < TEST_SIZE < 1:
        raise ValueError("TEST_SIZE musi znajdować się w przedziale (0, 1).")

    if CV_N_SPLITS < 2:
        raise ValueError("CV_N_SPLITS musi być większe lub równe 2.")

    if not 0 < DECISION_THRESHOLD < 1:
        raise ValueError(
            "DECISION_THRESHOLD musi znajdować się w przedziale (0, 1)."
        )

    if ACTIVE_IMPORTANCE_TOLERANCE < 0:
        raise ValueError(
            "ACTIVE_IMPORTANCE_TOLERANCE nie może być ujemne."
        )

    if EARLY_STOPPING_ENABLED:
        if EARLY_STOPPING_ROUNDS < 1:
            raise ValueError(
                "EARLY_STOPPING_ROUNDS musi być większe lub równe 1."
            )

        if not 0 < EARLY_STOPPING_VALIDATION_SIZE < 1:
            raise ValueError(
                "EARLY_STOPPING_VALIDATION_SIZE musi znajdować się "
                "w przedziale (0, 1)."
            )


def value_for_mlflow(value):
    if value is None:
        return "None"

    if isinstance(value, list):
        return ", ".join(map(str, value))

    return value


def create_xgboost_classifier(
    n_estimators: int,
    early_stopping_rounds: int | None
) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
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


def create_pipeline(
    n_estimators: int,
    early_stopping_rounds: int | None = None
) -> Pipeline:
    categorical_transformer = OneHotEncoder(
        drop=ONE_HOT_DROP,
        handle_unknown=ONE_HOT_HANDLE_UNKNOWN
    )

    preprocessor = ColumnTransformer(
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

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                create_xgboost_classifier(
                    n_estimators,
                    early_stopping_rounds
                )
            )
        ]
    )


def fit_pipeline(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    use_early_stopping: bool
) -> tuple[Pipeline, int]:
    """Zwraca dopasowany pipeline oraz faktycznie użytą liczbę drzew."""
    if not use_early_stopping:
        pipeline = create_pipeline(XGB_N_ESTIMATORS)
        pipeline.fit(X_fit, y_fit)

        return pipeline, XGB_N_ESTIMATORS

    pipeline = create_pipeline(XGB_N_ESTIMATORS, EARLY_STOPPING_ROUNDS)

    X_es_train, X_es_val, y_es_train, y_es_val = train_test_split(
        X_fit,
        y_fit,
        test_size=EARLY_STOPPING_VALIDATION_SIZE,
        random_state=EARLY_STOPPING_RANDOM_STATE,
        stratify=y_fit
    )

    # Pipeline nie transformuje eval_set, dlatego preprocessor
    # i model są dopasowywane osobno.
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_es_train_transformed = preprocessor.fit_transform(X_es_train)
    X_es_val_transformed = preprocessor.transform(X_es_val)

    model.fit(
        X_es_train_transformed,
        y_es_train,
        eval_set=[(X_es_val_transformed, y_es_val)],
        verbose=False
    )

    # predict_proba automatycznie używa drzew do best_iteration.
    return pipeline, int(model.best_iteration + 1)


def get_positive_class_index(fitted_pipeline: Pipeline) -> int:
    model_classes = list(fitted_pipeline.named_steps["model"].classes_)

    if POSITIVE_CLASS_LABEL not in model_classes:
        raise ValueError(
            f"Model nie zawiera klasy pozytywnej {POSITIVE_CLASS_LABEL}. "
            f"Dostępne klasy: {model_classes}"
        )

    return model_classes.index(POSITIVE_CLASS_LABEL)


def count_active_features(fitted_pipeline: Pipeline) -> tuple[int, int, float]:
    importances = fitted_pipeline.named_steps["model"].feature_importances_
    active_mask = importances > ACTIVE_IMPORTANCE_TOLERANCE

    active_features = int(active_mask.sum())
    inactive_features = int((~active_mask).sum())
    active_features_ratio = float(active_features / len(importances))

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
        X_fold_train = X_train.iloc[fold_train_indices]
        X_fold_val = X_train.iloc[fold_val_indices]
        y_fold_train = y_train.iloc[fold_train_indices]
        y_fold_val = y_train.iloc[fold_val_indices]

        fold_pipeline, fold_best_n_estimators = fit_pipeline(
            X_fold_train,
            y_fold_train,
            use_early_stopping=EARLY_STOPPING_ENABLED
        )

        fold_positive_class_index = get_positive_class_index(fold_pipeline)
        fold_y_proba = fold_pipeline.predict_proba(X_fold_val)[
            :,
            fold_positive_class_index
        ]

        fold_log_loss = log_loss(y_fold_val, fold_y_proba)
        fold_brier = brier_score_loss(y_fold_val, fold_y_proba)
        fold_roc_auc = roc_auc_score(y_fold_val, fold_y_proba)

        # LogLoss na zbiorze treningowym foldu — pozwala ocenić przeuczenie.
        fold_y_train_proba = fold_pipeline.predict_proba(X_fold_train)[
            :,
            fold_positive_class_index
        ]
        fold_train_log_loss = log_loss(y_fold_train, fold_y_train_proba)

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
                "best_n_estimators": fold_best_n_estimators,
                "train_log_loss": float(fold_train_log_loss),
                "log_loss": float(fold_log_loss),
                "brier_score": float(fold_brier),
                "roc_auc": float(fold_roc_auc),
                "active_features": fold_active_features,
                "inactive_features": fold_inactive_features,
                "active_features_ratio": fold_active_features_ratio
            }
        )

        print(
            f"Fold {fold_number}/{CV_N_SPLITS}: "
            f"LogLoss={fold_log_loss:.6f}, "
            f"Brier={fold_brier:.6f}, "
            f"ROC AUC={fold_roc_auc:.6f}, "
            f"drzewa={fold_best_n_estimators}"
        )

    cv_results_dataframe = pd.DataFrame(cv_results)
    cv_results_dataframe.to_csv(CV_RESULTS_PATH, index=False)

    mean_cv_train_log_loss = float(
        cv_results_dataframe["train_log_loss"].mean()
    )
    std_cv_train_log_loss = float(
        cv_results_dataframe["train_log_loss"].std(ddof=1)
    )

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

    mean_cv_best_n_estimators = float(
        cv_results_dataframe["best_n_estimators"].mean()
    )
    std_cv_best_n_estimators = float(
        cv_results_dataframe["best_n_estimators"].std(ddof=1)
    )

    # Liczba drzew końcowego modelu dopasowanego do całego X_train.
    final_n_estimators = (
        int(cv_results_dataframe["best_n_estimators"].median())
        if EARLY_STOPPING_ENABLED
        else XGB_N_ESTIMATORS
    )

    # Różnica między LogLoss walidacyjnym a treningowym.
    # Duża wartość oznacza przeuczenie modelu.
    mean_cv_log_loss_gap = mean_cv_log_loss - mean_cv_train_log_loss

    print("\nCross-validation:")
    print(
        f"LogLoss (train): {mean_cv_train_log_loss:.6f} "
        f"+/- {std_cv_train_log_loss:.6f}"
    )
    print(
        f"LogLoss: {mean_cv_log_loss:.6f} "
        f"+/- {std_cv_log_loss:.6f}"
    )
    print(f"LogLoss gap (val - train): {mean_cv_log_loss_gap:.6f}")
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
    print(
        f"Liczba drzew: {mean_cv_best_n_estimators:.1f} "
        f"+/- {std_cv_best_n_estimators:.1f} "
        f"(model końcowy: {final_n_estimators})"
    )

    pipeline = create_pipeline(final_n_estimators)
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
    importances = fitted_model.feature_importances_
    active_mask = importances > ACTIVE_IMPORTANCE_TOLERANCE

    feature_importances_dataframe = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "importance": importances,
            "importance_type": XGB_IMPORTANCE_TYPE,
            "is_active": active_mask
        }
    ).sort_values(
        by="importance",
        ascending=False
    )

    feature_importances_dataframe.to_csv(
        FEATURE_IMPORTANCES_PATH,
        index=False
    )

    metrics = {
        # Cross-validation
        "mean_cv_train_log_loss": mean_cv_train_log_loss,
        "std_cv_train_log_loss": std_cv_train_log_loss,
        "mean_cv_log_loss": mean_cv_log_loss,
        "std_cv_log_loss": std_cv_log_loss,
        "mean_cv_log_loss_gap": mean_cv_log_loss_gap,
        "mean_cv_brier": mean_cv_brier,
        "std_cv_brier": std_cv_brier,
        "mean_cv_roc_auc": mean_cv_roc_auc,
        "std_cv_roc_auc": std_cv_roc_auc,
        "mean_cv_active_features": mean_cv_active_features,
        "std_cv_active_features": std_cv_active_features,
        "mean_cv_best_n_estimators": mean_cv_best_n_estimators,
        "std_cv_best_n_estimators": std_cv_best_n_estimators,
        "final_n_estimators": final_n_estimators,

        # Końcowy test
        "test_roc_auc": float(roc_auc),
        "test_log_loss": float(loss),
        "test_brier_score": float(brier),

        # Aktywne cechy końcowego modelu
        "active_features": active_features,
        "inactive_features": inactive_features,
        "active_features_ratio": active_features_ratio,
        "total_transformed_features": int(len(importances)),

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
    print(f"Aktywne cechy: {active_features}/{len(importances)}")
    print("Confusion matrix:")
    print(cm)

    experiment_parameters = {
        "model_type": "XGBClassifier",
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

        "scaler": "None",

        "encoder": "OneHotEncoder",
        "one_hot_drop": ONE_HOT_DROP,
        "one_hot_handle_unknown": ONE_HOT_HANDLE_UNKNOWN,

        "early_stopping_enabled": EARLY_STOPPING_ENABLED,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "early_stopping_validation_size": EARLY_STOPPING_VALIDATION_SIZE,
        "early_stopping_random_state": EARLY_STOPPING_RANDOM_STATE,

        "xgb_n_estimators": XGB_N_ESTIMATORS,
        "final_n_estimators": final_n_estimators,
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
        "xgb_eval_metric": XGB_EVAL_METRIC,
        "xgb_importance_type": XGB_IMPORTANCE_TYPE,
        "xgb_random_state": XGB_RANDOM_STATE,

        "active_importance_tolerance": ACTIVE_IMPORTANCE_TOLERANCE,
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
            "mean_cv_train_log_loss": mean_cv_train_log_loss,
            "std_cv_train_log_loss": std_cv_train_log_loss,
            "mean_cv_log_loss": mean_cv_log_loss,
            "std_cv_log_loss": std_cv_log_loss,
            "mean_cv_log_loss_gap": mean_cv_log_loss_gap,
            "mean_cv_brier": mean_cv_brier,
            "std_cv_brier": std_cv_brier,
            "mean_cv_roc_auc": mean_cv_roc_auc,
            "std_cv_roc_auc": std_cv_roc_auc,
            "mean_cv_active_features": mean_cv_active_features,
            "std_cv_active_features": std_cv_active_features,
            "mean_cv_best_n_estimators": mean_cv_best_n_estimators,
            "std_cv_best_n_estimators": std_cv_best_n_estimators,
            "final_n_estimators": final_n_estimators,

            # Końcowy test — nie używaj do strojenia hiperparametrów.
            "test_roc_auc": roc_auc,
            "test_log_loss": loss,
            "test_brier_score": brier,

            # Aktywne cechy modelu dopasowanego do całego X_train.
            "active_features": active_features,
            "inactive_features": inactive_features,
            "active_features_ratio": active_features_ratio,
            "total_transformed_features": len(importances),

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
    plt.title("ROC Curve - XGBoost")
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
        name="XGBoost"
    )

    plt.title("Calibration Curve – XGBoost")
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
    mlflow.log_artifact(str(FEATURE_IMPORTANCES_PATH))

    # SKOPS nie obsługuje obiektów XGBoost bez ręcznego zaufania wielu typom,
    # dlatego pipeline jest zapisywany w formacie cloudpickle.
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        artifact_path="model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
    )

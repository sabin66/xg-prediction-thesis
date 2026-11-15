"""Przeszukiwanie hiperparametrów XGBoost z walidacją krzyżową.

Każda konfiguracja jest logowana jako osobny (zagnieżdżony) run MLflow.
Zbiór testowy jest wydzielany identycznie jak w 08_xgboost_cv.py,
ale NIE jest używany — wybór konfiguracji odbywa się wyłącznie
na podstawie mean_cv_log_loss. Najlepszą konfigurację należy następnie
przepisać do 08_xgboost_cv.py i uruchomić go w celu oceny na zbiorze testowym.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    ParameterGrid,
    ParameterSampler
)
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

# Musi być identyczne jak w 08_xgboost_cv.py.
TEST_SIZE = 0.25
SPLIT_RANDOM_STATE = 29
STRATIFY_SPLIT = True
SHUFFLE_DATA = True

CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 29

ONE_HOT_DROP = None
ONE_HOT_HANDLE_UNKNOWN = "ignore"

# Early stopping — liczba drzew jest dobierana automatycznie w każdym foldzie,
# dlatego n_estimators nie występuje w przestrzeni przeszukiwania.
EARLY_STOPPING_ROUNDS = 50
EARLY_STOPPING_VALIDATION_SIZE = 0.1
EARLY_STOPPING_RANDOM_STATE = 29
MAX_N_ESTIMATORS = 3000

# "random" — losowe N_ITERATIONS konfiguracji z SEARCH_SPACE,
# "grid" — wszystkie kombinacje SEARCH_SPACE.
SEARCH_STRATEGY = "random"
N_ITERATIONS = 200
SEARCH_RANDOM_STATE = 29

SEARCH_SPACE = {
    "learning_rate": [0.02, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5, 6],
    "min_child_weight": [1, 5, 10, 20, 50],
    "subsample": [0.6, 0.7, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.8, 1.0],
    "gamma": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [1.0, 3.0, 5.0, 10.0],
    "reg_alpha": [0.0, 0.1, 1.0]
}

# Stałe parametry XGBoost (nie są przeszukiwane).
# scale_pos_weight=1.0 zachowuje kalibrację prawdopodobieństw xG.
FIXED_XGB_PARAMETERS = {
    "max_delta_step": 0,
    "scale_pos_weight": 1.0,
    "tree_method": "hist",
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_jobs": -1,
    "random_state": 29
}

POSITIVE_CLASS_LABEL = 1

ARTIFACTS_DIRECTORY = Path("data/processed/xgboost_search")
PARENT_RUN_NAME = (
    f"xgb_search-{SEARCH_STRATEGY}"
    + (f"_n-{N_ITERATIONS}" if SEARCH_STRATEGY == "random" else "")
)
SEARCH_RESULTS_PATH = ARTIFACTS_DIRECTORY / f"{PARENT_RUN_NAME}.csv"

# Liczba najlepszych konfiguracji wypisywanych na końcu.
TOP_N_TO_PRINT = 10


def validate_configuration() -> None:
    if SEARCH_STRATEGY not in {"random", "grid"}:
        raise ValueError(
            f"Nieobsługiwana strategia przeszukiwania: {SEARCH_STRATEGY}"
        )

    if SEARCH_STRATEGY == "random" and N_ITERATIONS < 1:
        raise ValueError("N_ITERATIONS musi być większe lub równe 1.")

    if CV_N_SPLITS < 2:
        raise ValueError("CV_N_SPLITS musi być większe lub równe 2.")

    if not 0 < EARLY_STOPPING_VALIDATION_SIZE < 1:
        raise ValueError(
            "EARLY_STOPPING_VALIDATION_SIZE musi znajdować się "
            "w przedziale (0, 1)."
        )

    if FIXED_XGB_PARAMETERS["scale_pos_weight"] != 1.0:
        print(
            "UWAGA: scale_pos_weight != 1.0 psuje kalibrację "
            "prawdopodobieństw xG."
        )


def create_candidates() -> list[dict]:
    if SEARCH_STRATEGY == "grid":
        return list(ParameterGrid(SEARCH_SPACE))

    # Przy samych listach ParameterSampler losuje bez powtórzeń.
    return list(
        ParameterSampler(
            SEARCH_SPACE,
            n_iter=N_ITERATIONS,
            random_state=SEARCH_RANDOM_STATE
        )
    )


def create_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_COLUMNS),
            ("binary", "passthrough", BINARY_COLUMNS),
            (
                "categorical",
                OneHotEncoder(
                    drop=ONE_HOT_DROP,
                    handle_unknown=ONE_HOT_HANDLE_UNKNOWN
                ),
                CATEGORICAL_COLUMNS
            )
        ],
        remainder="drop"
    )


def fit_with_early_stopping(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    parameters: dict
) -> tuple[Pipeline, int]:
    X_es_train, X_es_val, y_es_train, y_es_val = train_test_split(
        X_fit,
        y_fit,
        test_size=EARLY_STOPPING_VALIDATION_SIZE,
        random_state=EARLY_STOPPING_RANDOM_STATE,
        stratify=y_fit
    )

    preprocessor = create_preprocessor()
    X_es_train_transformed = preprocessor.fit_transform(X_es_train)
    X_es_val_transformed = preprocessor.transform(X_es_val)

    model = XGBClassifier(
        n_estimators=MAX_N_ESTIMATORS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        **FIXED_XGB_PARAMETERS,
        **parameters
    )

    model.fit(
        X_es_train_transformed,
        y_es_train,
        eval_set=[(X_es_val_transformed, y_es_val)],
        verbose=False
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    return pipeline, int(model.best_iteration + 1)


def evaluate_candidate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    parameters: dict
) -> dict:
    fold_results = []

    for fold_train_indices, fold_val_indices in cv.split(X_train, y_train):
        X_fold_train = X_train.iloc[fold_train_indices]
        X_fold_val = X_train.iloc[fold_val_indices]
        y_fold_train = y_train.iloc[fold_train_indices]
        y_fold_val = y_train.iloc[fold_val_indices]

        pipeline, best_n_estimators = fit_with_early_stopping(
            X_fold_train,
            y_fold_train,
            parameters
        )

        model_classes = list(pipeline.named_steps["model"].classes_)
        positive_class_index = model_classes.index(POSITIVE_CLASS_LABEL)

        y_val_proba = pipeline.predict_proba(X_fold_val)[
            :,
            positive_class_index
        ]
        y_train_proba = pipeline.predict_proba(X_fold_train)[
            :,
            positive_class_index
        ]

        fold_results.append(
            {
                "train_log_loss": log_loss(y_fold_train, y_train_proba),
                "log_loss": log_loss(y_fold_val, y_val_proba),
                "brier_score": brier_score_loss(y_fold_val, y_val_proba),
                "roc_auc": roc_auc_score(y_fold_val, y_val_proba),
                "best_n_estimators": best_n_estimators
            }
        )

    folds = pd.DataFrame(fold_results)

    mean_cv_log_loss = float(folds["log_loss"].mean())
    mean_cv_train_log_loss = float(folds["train_log_loss"].mean())

    return {
        "mean_cv_log_loss": mean_cv_log_loss,
        "std_cv_log_loss": float(folds["log_loss"].std(ddof=1)),
        "mean_cv_train_log_loss": mean_cv_train_log_loss,
        "mean_cv_log_loss_gap": mean_cv_log_loss - mean_cv_train_log_loss,
        "mean_cv_brier": float(folds["brier_score"].mean()),
        "std_cv_brier": float(folds["brier_score"].std(ddof=1)),
        "mean_cv_roc_auc": float(folds["roc_auc"].mean()),
        "std_cv_roc_auc": float(folds["roc_auc"].std(ddof=1)),
        "mean_cv_best_n_estimators": float(
            folds["best_n_estimators"].mean()
        ),
        "median_cv_best_n_estimators": float(
            folds["best_n_estimators"].median()
        ),
        "max_cv_best_n_estimators": int(folds["best_n_estimators"].max())
    }


def create_run_name(parameters: dict) -> str:
    return (
        f"xgb_lr-{parameters['learning_rate']:g}"
        f"_depth-{parameters['max_depth']}"
        f"_mcw-{parameters['min_child_weight']:g}"
        f"_sub-{parameters['subsample']:g}"
        f"_col-{parameters['colsample_bytree']:g}"
        f"_gamma-{parameters['gamma']:g}"
        f"_alpha-{parameters['reg_alpha']:g}"
        f"_lambda-{parameters['reg_lambda']:g}"
    )


validate_configuration()
ARTIFACTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(SHOTS_PATH)

missing_columns = [
    column
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]
    if column not in data.columns
]

if missing_columns:
    raise ValueError(f"Brakujące kolumny: {missing_columns}")

X = data[FEATURE_COLUMNS].copy()
y = data[TARGET_COLUMN].copy()

# Zbiór testowy jest wydzielany tylko po to, aby CV działało
# na dokładnie tym samym X_train co w 08_xgboost_cv.py.
X_train, _, y_train, _ = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=SPLIT_RANDOM_STATE,
    shuffle=SHUFFLE_DATA,
    stratify=y if STRATIFY_SPLIT else None
)

cv = StratifiedKFold(
    n_splits=CV_N_SPLITS,
    shuffle=CV_SHUFFLE,
    random_state=CV_RANDOM_STATE if CV_SHUFFLE else None
)

candidates = create_candidates()
print(f"Liczba konfiguracji do sprawdzenia: {len(candidates)}")

mlflow.set_experiment(EXPERIMENT_NAME)

search_results = []

with mlflow.start_run(run_name=PARENT_RUN_NAME):
    mlflow.log_params(
        {
            "search_strategy": SEARCH_STRATEGY,
            "n_candidates": len(candidates),
            "search_random_state": SEARCH_RANDOM_STATE,
            "cv_n_splits": CV_N_SPLITS,
            "cv_random_state": CV_RANDOM_STATE,
            "split_random_state": SPLIT_RANDOM_STATE,
            "test_size": TEST_SIZE,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "early_stopping_validation_size": EARLY_STOPPING_VALIDATION_SIZE,
            "max_n_estimators": MAX_N_ESTIMATORS,
            "search_space": str(SEARCH_SPACE)
        }
    )

    for candidate_number, parameters in enumerate(candidates, start=1):
        run_name = create_run_name(parameters)
        start_time = time.perf_counter()

        with mlflow.start_run(run_name=run_name, nested=True):
            result = evaluate_candidate(X_train, y_train, cv, parameters)
            elapsed_seconds = time.perf_counter() - start_time

            mlflow.log_params(
                {
                    "model_type": "XGBClassifier",
                    "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                    "max_n_estimators": MAX_N_ESTIMATORS,
                    **{
                        f"xgb_{name}": value
                        for name, value in {
                            **FIXED_XGB_PARAMETERS,
                            **parameters
                        }.items()
                    }
                }
            )
            mlflow.log_metrics(
                {**result, "elapsed_seconds": elapsed_seconds}
            )

        search_results.append(
            {
                "run_name": run_name,
                **parameters,
                **result,
                "elapsed_seconds": elapsed_seconds
            }
        )

        # Zapis po każdej konfiguracji — przerwanie nie traci wyników.
        pd.DataFrame(search_results).sort_values(
            by="mean_cv_log_loss"
        ).to_csv(SEARCH_RESULTS_PATH, index=False)

        if result["max_cv_best_n_estimators"] >= MAX_N_ESTIMATORS:
            print(
                "  UWAGA: early stopping nie zatrzymał treningu — "
                "zwiększ MAX_N_ESTIMATORS."
            )

        print(
            f"[{candidate_number}/{len(candidates)}] {run_name}: "
            f"LogLoss={result['mean_cv_log_loss']:.6f} "
            f"+/- {result['std_cv_log_loss']:.6f}, "
            f"gap={result['mean_cv_log_loss_gap']:.4f}, "
            f"drzewa={result['median_cv_best_n_estimators']:.0f}, "
            f"{elapsed_seconds:.1f}s"
        )

    results_dataframe = pd.DataFrame(search_results).sort_values(
        by="mean_cv_log_loss"
    )
    results_dataframe.to_csv(SEARCH_RESULTS_PATH, index=False)

    best = results_dataframe.iloc[0]

    mlflow.log_metrics(
        {
            "best_mean_cv_log_loss": float(best["mean_cv_log_loss"]),
            "best_std_cv_log_loss": float(best["std_cv_log_loss"]),
            "best_mean_cv_brier": float(best["mean_cv_brier"]),
            "best_mean_cv_roc_auc": float(best["mean_cv_roc_auc"])
        }
    )
    mlflow.log_param("best_run_name", best["run_name"])
    mlflow.log_artifact(str(SEARCH_RESULTS_PATH))

columns_to_print = [
    "run_name",
    "mean_cv_log_loss",
    "std_cv_log_loss",
    "mean_cv_log_loss_gap",
    "mean_cv_brier",
    "mean_cv_roc_auc",
    "median_cv_best_n_estimators"
]

with pd.option_context("display.width", 250, "display.max_colwidth", 90):
    print(f"\nTop {TOP_N_TO_PRINT} konfiguracji (wg mean_cv_log_loss):")
    print(
        results_dataframe[columns_to_print]
        .head(TOP_N_TO_PRINT)
        .to_string(index=False)
    )

# Konfiguracje nieodróżnialne od najlepszej (w granicach 1 std).
tolerance = float(best["mean_cv_log_loss"] + best["std_cv_log_loss"])
equivalent = results_dataframe[
    results_dataframe["mean_cv_log_loss"] <= tolerance
]
print(
    f"\nKonfiguracje w granicach 1 std od najlepszej "
    f"(LogLoss <= {tolerance:.6f}): {len(equivalent)}"
)
print(f"Wyniki zapisano w: {SEARCH_RESULTS_PATH}")

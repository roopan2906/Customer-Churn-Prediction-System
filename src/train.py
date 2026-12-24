"""Model training, cross-validation, and hyperparameter tuning script.

Trains and compares 5 classifiers using 5-fold Stratified CV and focused
``RandomizedSearchCV`` grids on the training set (with SMOTE inside the
pipeline to prevent data leakage):
1. Logistic Regression (baseline)
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM

Exports ``models/metrics_summary.csv`` and saves the best model pipeline and
preprocessing bundle via ``joblib``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features import TARGET_COL, build_pipeline, extract_feature_names, get_feature_columns

warnings.filterwarnings("ignore")

TRAIN_PATH = Path("data/processed/train.csv")
MODELS_DIR = Path("models")
RANDOM_STATE = 42


def get_model_configs(random_state: int = RANDOM_STATE) -> List[Dict[str, Any]]:
    """Return model definitions and focused hyperparameter search grids."""
    return [
        {
            "name": "Logistic Regression",
            "model": LogisticRegression(max_iter=1000, random_state=random_state),
            "params": {
                "model__C": [0.01, 0.1, 0.5, 1.0, 5.0],
                "model__penalty": ["l2"],
            },
            "n_iter": 5,
        },
        {
            "name": "Decision Tree",
            "model": DecisionTreeClassifier(random_state=random_state),
            "params": {
                "model__max_depth": [4, 6, 8, 12],
                "model__min_samples_split": [5, 10, 20],
                "model__min_samples_leaf": [2, 5, 10],
            },
            "n_iter": 8,
        },
        {
            "name": "Random Forest",
            "model": RandomForestClassifier(random_state=random_state, n_jobs=1),
            "params": {
                "model__n_estimators": [120, 200],
                "model__max_depth": [6, 10, 14],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
            "n_iter": 6,
        },
        {
            "name": "XGBoost",
            "model": XGBClassifier(
                random_state=random_state,
                eval_metric="logloss",
                n_jobs=1,
                verbosity=0,
            ),
            "params": {
                "model__n_estimators": [120, 200],
                "model__max_depth": [3, 4, 6],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
            },
            "n_iter": 6,
        },
        {
            "name": "LightGBM",
            "model": LGBMClassifier(
                random_state=random_state,
                n_jobs=1,
                verbose=-1,
            ),
            "params": {
                "model__n_estimators": [120, 200],
                "model__max_depth": [3, 5, 8],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__num_leaves": [15, 31],
                "model__subsample": [0.8, 1.0],
            },
            "n_iter": 6,
        },
    ]


def train_and_evaluate(
    train_path: Path = TRAIN_PATH,
    models_dir: Path = MODELS_DIR,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Train all 5 models with 5-fold stratified CV and save the best artifacts."""
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]

    numeric_cols, categorical_cols = get_feature_columns(train_df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}

    for cfg in get_model_configs(random_state):
        name = cfg["name"]
        print(f"Training & tuning: {name} ...")
        pipeline = build_pipeline(cfg["model"], numeric_cols, categorical_cols, random_state)
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=cfg["params"],
            n_iter=cfg["n_iter"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            random_state=random_state,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_est = search.best_estimator_

        cv_scores = cross_validate(
            best_est, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
        )

        row = {
            "model": name,
            "accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
            "accuracy_std": float(np.std(cv_scores["test_accuracy"])),
            "precision_mean": float(np.mean(cv_scores["test_precision"])),
            "precision_std": float(np.std(cv_scores["test_precision"])),
            "recall_mean": float(np.mean(cv_scores["test_recall"])),
            "recall_std": float(np.std(cv_scores["test_recall"])),
            "f1_mean": float(np.mean(cv_scores["test_f1"])),
            "f1_std": float(np.std(cv_scores["test_f1"])),
            "roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
            "roc_auc_std": float(np.std(cv_scores["test_roc_auc"])),
            "best_params": str(search.best_params_),
        }
        results.append(row)
        fitted_models[name] = best_est
        print(
            f"  -> ROC-AUC: {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f} | "
            f"F1: {row['f1_mean']:.4f} ± {row['f1_std']:.4f} | "
            f"Recall: {row['recall_mean']:.4f}"
        )

    summary_df = pd.DataFrame(results).sort_values(
        by=["roc_auc_mean", "f1_mean"], ascending=[False, False]
    ).reset_index(drop=True)

    models_dir.mkdir(parents=True, exist_ok=True)
    summary_path = models_dir / "metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    best_name = str(summary_df.loc[0, "model"])
    best_pipeline = fitted_models[best_name]

    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = extract_feature_names(preprocessor)

    joblib.dump(best_pipeline, models_dir / "best_model.pkl")
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "feature_names": feature_names,
            "best_model_name": best_name,
        },
        models_dir / "preprocessing.pkl",
    )

    print(f"\nBest model: {best_name} (ROC-AUC={summary_df.loc[0, 'roc_auc_mean']:.4f})")
    print(f"Saved metrics to {summary_path}")
    print(f"Saved model bundle to {models_dir / 'best_model.pkl'} & {models_dir / 'preprocessing.pkl'}")
    return summary_df


def main() -> None:
    """CLI entrypoint for model training."""
    parser = argparse.ArgumentParser(description="Train and compare churn prediction models.")
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    train_and_evaluate(args.train_path, args.models_dir)


if __name__ == "__main__":
    main()

"""Feature engineering pipeline for Customer Churn Prediction System.

Defines the scikit-learn ``ColumnTransformer`` and imbalanced-learn ``Pipeline``
combining:
1. ``StandardScaler`` on numeric features (fit strictly on training data)
2. ``OneHotEncoder(drop="first", handle_unknown="ignore")`` on categorical features
3. ``SMOTE`` oversampling strictly inside the training pipeline (never applied
   to validation or test sets)
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COL = "Churn"
NUMERIC_FEATURES: List[str] = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return ``(numeric_cols, categorical_cols)`` excluding the target column."""
    feature_df = df.drop(columns=[TARGET_COL], errors="ignore")
    numeric_cols = [c for c in NUMERIC_FEATURES if c in feature_df.columns]
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> ColumnTransformer:
    """Build a ``ColumnTransformer`` for scaling numeric and encoding categoricals.

    Numeric columns are standardized with zero mean and unit variance.
    Categorical columns are one-hot encoded with ``drop='first'`` to avoid
    multicollinearity and ``handle_unknown='ignore'`` for safe inference.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def build_pipeline(
    model: object,
    numeric_cols: List[str],
    categorical_cols: List[str],
    random_state: int = RANDOM_STATE,
    use_smote: bool = True,
) -> ImbPipeline:
    """Create an end-to-end imbalanced-learn pipeline.

    Steps:
        1. ``preprocessor``: StandardScaler + OneHotEncoder(drop='first')
        2. ``smote`` (optional): SMOTE applied only during ``fit()``
        3. ``model``: downstream classifier
    """
    steps = [("preprocessor", build_preprocessor(numeric_cols, categorical_cols))]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("model", model))
    return ImbPipeline(steps=steps)


def extract_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return clean output feature names from a fitted ``ColumnTransformer``."""
    raw_names = preprocessor.get_feature_names_out()
    return [name.replace("num__", "").replace("cat__", "") for name in raw_names]

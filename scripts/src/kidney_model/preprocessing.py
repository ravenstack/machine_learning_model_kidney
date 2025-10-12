"""Construção dos pipelines de pré-processamento."""

from __future__ import annotations

from typing import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def build_preprocessor(feature_names: Iterable[str]) -> ColumnTransformer:
    """Cria um pré-processador com imputação, escala e codificação one-hot."""

    feature_set = list(feature_names)
    numeric_features = [
        feature for feature in NUMERIC_FEATURES if feature in feature_set
    ]
    categorical_features = [
        feature for feature in CATEGORICAL_FEATURES if feature in feature_set
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
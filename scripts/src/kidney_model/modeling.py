"""Definição de modelos e grades de hiperparâmetros."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from sklearn.base import ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import DEFAULT_RANDOM_STATE
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@dataclass(frozen=True)
class ModelConfig:
    """Modelo e grade de hiperparâmetros associados."""

    name: str
    estimator: ClassifierMixin
    param_grid: Dict[str, List]


def get_default_model_grid() -> List[ModelConfig]:
    """Retorna a lista de modelos padrão do projeto."""

    return [
        ModelConfig(
            name="logistic_regression",
            estimator=LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                solver="liblinear",
            ),
            param_grid={
                "model__C": [0.1, 1.0, 10.0],
            },
        ),
        ModelConfig(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=DEFAULT_RANDOM_STATE,
            ),
            param_grid={
                "model__max_depth": [None, 6, 10],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
        ModelConfig(
            name="gradient_boosting",
            estimator=GradientBoostingClassifier(random_state=DEFAULT_RANDOM_STATE),
            param_grid={
                "model__learning_rate": [0.05, 0.1],
                "model__n_estimators": [150, 250],
                "model__max_depth": [2, 3],
            },
        ),
    ]
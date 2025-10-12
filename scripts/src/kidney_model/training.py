"""Funções de alto nível para treino e avaliação dos modelos."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from . import data, preprocessing
from .config import ARTIFACT_DIR_NAMES, DEFAULT_RANDOM_STATE, TASKS
from .modeling import ModelConfig
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@dataclass
class EvaluationArtifacts:
    """Resultados calculados para uma combinação tarefa/modelo."""

    task_name: str
    model_name: str
    best_params: Dict[str, Any]
    metrics: Dict[str, float]
    classification_report: Dict[str, Any]
    confusion_matrix: List[List[int]]
    artifacts_path: Path


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _probabilities(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    model = pipeline.named_steps["model"]
    if hasattr(model, "predict_proba"):
        return pipeline.predict_proba(features)[:, 1]
    if hasattr(model, "decision_function"):
        scores = pipeline.decision_function(features)
        return (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
    raise AttributeError(
        "O modelo não fornece probabilidades nem função de decisão compatível."
    )


def evaluate_pipeline(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> Dict[str, float]:
    predictions = pipeline.predict(features)
    probabilities = _probabilities(pipeline, features)

    metrics = {
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions, zero_division=0),
        "f1": f1_score(target, predictions, zero_division=0),
        "roc_auc": roc_auc_score(target, probabilities),
    }

    return metrics


def train_single_model(
    *,
    task_name: str,
    dataset: data.TaskDataset,
    model_config: ModelConfig,
    artifacts_dir: Path,
    random_state: int = DEFAULT_RANDOM_STATE,
    test_size: float = 0.2,
    cv_splits: int = 5,
) -> EvaluationArtifacts:
    if task_name not in TASKS:
        raise KeyError(f"Tarefa desconhecida: {task_name}")
    task = TASKS[task_name]

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.target,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.target,
    )

    preprocessor = preprocessing.build_preprocessor(task.feature_columns)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", clone(model_config.estimator)),
        ]
    )

    cv = StratifiedKFold(
        n_splits=cv_splits, shuffle=True, random_state=random_state
    )
    grid_search = GridSearchCV(
        pipeline,
        param_grid=model_config.param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    best_pipeline: Pipeline = grid_search.best_estimator_

    metrics = evaluate_pipeline(best_pipeline, X_test, y_test)
    report = classification_report(
        y_test,
        best_pipeline.predict(X_test),
        zero_division=0,
        output_dict=True,
    )
    confusion = confusion_matrix(y_test, best_pipeline.predict(X_test)).tolist()

    model_dir = artifacts_dir / ARTIFACT_DIR_NAMES["models"]
    metrics_dir = artifacts_dir / ARTIFACT_DIR_NAMES["metrics"]
    _ensure_dir(model_dir)
    _ensure_dir(metrics_dir)

    model_path = model_dir / f"{task_name}_{model_config.name}.joblib"
    joblib.dump(best_pipeline, model_path)

    metrics_payload = {
        "task": task_name,
        "model": model_config.name,
        "best_params": grid_search.best_params_,
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": confusion,
    }
    metrics_path = metrics_dir / f"{task_name}_{model_config.name}.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, ensure_ascii=False, indent=2)

    return EvaluationArtifacts(
        task_name=task_name,
        model_name=model_config.name,
        best_params=grid_search.best_params_,
        metrics=metrics,
        classification_report=report,
        confusion_matrix=confusion,
        artifacts_path=model_path,
    )


def train_all_models(
    *,
    prepared_df: pd.DataFrame,
    task_names: Sequence[str],
    model_grid: Sequence[ModelConfig],
    artifacts_dir: Path,
    random_state: int = DEFAULT_RANDOM_STATE,
    test_size: float = 0.2,
    cv_splits: int = 5,
) -> List[EvaluationArtifacts]:
    results: List[EvaluationArtifacts] = []

    for task_name in task_names:
        encoded_dataset = data.split_features_and_target(prepared_df, task_name)
        for model_config in model_grid:
            result = train_single_model(
                task_name=task_name,
                dataset=encoded_dataset,
                model_config=model_config,
                artifacts_dir=artifacts_dir,
                random_state=random_state,
                test_size=test_size,
                cv_splits=cv_splits,
            )
            results.append(result)

    return results
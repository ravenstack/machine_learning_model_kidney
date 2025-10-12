"""Funções utilitárias para carregamento e preparação dos dados."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from .config import TASKS
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@dataclass
class TaskDataset:
    """Estrutura com os dados separados por tarefa."""

    features: pd.DataFrame
    target: pd.Series


def load_waitlist_data(csv_path: Path, *, encoding: str = "latin1") -> pd.DataFrame:
    """Carrega o dataset da lista de espera de transplante."""

    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {csv_path}")

    return pd.read_csv(csv_path, encoding=encoding)


def normalize_waitlist_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza colunas do dataset em uma cópia do DataFrame original."""

    normalized = df.copy()

    date_columns = [
        "date",
        "date_acutal",
        "death_date",
        "transplant_date",
    ]
    for column in date_columns:
        if column in normalized.columns:
            normalized[column] = pd.to_datetime(
                normalized[column], errors="coerce"
            )

    boolean_columns = [
        "diabetes",
        "prior_transplant",
        "Transplant_Y_N",
        "death",
        "patient_still_on_list",
    ]
    for column in boolean_columns:
        if column in normalized.columns:
            normalized[column] = normalized[column].replace(
                {
                    "Sim": "Sim",
                    "Não": "Não",
                    "Yes": "Sim",
                    "No": "Não",
                }
            )

    return normalized


def encode_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona colunas numéricas de alvo conforme as configurações das tarefas."""

    encoded = df.copy()
    for task in TASKS.values():
        if task.target_column not in encoded.columns:
            raise KeyError(
                f"Coluna alvo '{task.target_column}' não encontrada no dataset"
            )
        encoded[f"{task.name}_target"] = (
            encoded[task.target_column].map(task.labels_mapping).astype("Int64")
        )

    return encoded


def split_features_and_target(
    df: pd.DataFrame, task_name: str
) -> TaskDataset:
    """Separa `X` e `y` para a tarefa informada."""

    if task_name not in TASKS:
        raise KeyError(f"Tarefa desconhecida: {task_name}")

    task = TASKS[task_name]
    missing_features = [
        feature for feature in task.feature_columns if feature not in df.columns
    ]
    if missing_features:
        raise KeyError(
            "As seguintes colunas necessárias não estão presentes no dataset: "
            + ", ".join(missing_features)
        )

    target_column = f"{task.name}_target"
    if target_column not in df.columns:
        raise KeyError(
            "Coluna alvo codificada não encontrada. Garanta que 'encode_targets' "
            "foi executado."
        )

    target_series = df[target_column]
    valid_mask = target_series.notna()

    features = df.loc[valid_mask, task.feature_columns]
    target = target_series.loc[valid_mask].astype(np.int64)

    return TaskDataset(features=features, target=target)
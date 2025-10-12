"""Configurações centrais para o pipeline de modelagem."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@dataclass(frozen=True)
class TaskConfig:
    """Configuração de uma tarefa de modelagem supervisionada."""

    name: str
    target_column: str
    positive_label: str
    negative_label: str
    feature_columns: List[str]
    description: str = ""

    @property
    def labels_mapping(self) -> Dict[str, int]:
        """Mapeamento padrão de rótulos textuais para valores binários."""

        return {
            self.negative_label: 0,
            self.positive_label: 1,
        }


NUMERIC_FEATURES: List[str] = [
    "age_at_list_registration",
    "time_on_Dialysis",
    "cPRA",
    "number_transfusion",
    "number_prior_transplant",
]

CATEGORICAL_FEATURES: List[str] = [
    "Blood_type",
    "underline_disease",
    "prior_transplant",
    "sex",
    "race",
    "diabetes",
]


TASKS: Dict[str, TaskConfig] = {
    "death_on_waitlist": TaskConfig(
        name="death_on_waitlist",
        target_column="death",
        positive_label="Sim",
        negative_label="Não",
        feature_columns=[
            "age_at_list_registration",
            "diabetes",
            "Blood_type",
            "underline_disease",
            "prior_transplant",
            "sex",
            "cPRA",
            "race",
            "number_transfusion",
            "time_on_Dialysis",
        ],
        description="Probabilidade do paciente morrer enquanto aguarda na fila",
    ),
    "transplant_received": TaskConfig(
        name="transplant_received",
        target_column="Transplant_Y_N",
        positive_label="Sim",
        negative_label="Não",
        feature_columns=[
            "age_at_list_registration",
            "cPRA",
            "Blood_type",
            "prior_transplant",
            "diabetes",
            "underline_disease",
            "number_prior_transplant",
            "sex",
            "race",
            "time_on_Dialysis",
        ],
        description="Probabilidade do paciente receber um transplante",
    ),
}


DEFAULT_RANDOM_STATE: int = 42

# Métricas calculadas por tarefa.
METRICS: List[str] = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]


ARTIFACT_DIR_NAMES = {
    "models": "models",
    "metrics": "metrics",
}
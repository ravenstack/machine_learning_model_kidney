"""Script de linha de comando para treinar os modelos do projeto."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kidney_model import config, data, modeling, training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina os modelos de transplante renal em Python puro."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/waitlist_kidney_brazil.csv"),
        help="Caminho para o arquivo CSV de dados.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Diretório onde os modelos e métricas serão salvos.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=list(config.TASKS.keys()),
        help="Tarefas a serem treinadas. Use os nomes definidos em config.TASKS.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporção do conjunto reservada para teste (entre 0 e 1).",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Número de folds para validação cruzada.",
    )

    return parser.parse_args()


def validate_tasks(tasks: Sequence[str]) -> Sequence[str]:
    unknown = [task for task in tasks if task not in config.TASKS]
    if unknown:
        available = ", ".join(config.TASKS.keys())
        raise ValueError(
            "Tarefas desconhecidas: "
            + ", ".join(unknown)
            + f". Valores válidos: {available}"
        )
    return tasks


def main() -> None:
    args = parse_args()
    selected_tasks = validate_tasks(args.tasks)

    raw_df = data.load_waitlist_data(args.data_path)
    normalized_df = data.normalize_waitlist_dataframe(raw_df)
    prepared_df = data.encode_targets(normalized_df)

    model_grid = modeling.get_default_model_grid()

    training.train_all_models(
        prepared_df=prepared_df,
        task_names=selected_tasks,
        model_grid=model_grid,
        artifacts_dir=args.artifacts_dir,
        random_state=config.DEFAULT_RANDOM_STATE,
        test_size=args.test_size,
        cv_splits=args.cv_splits,
    )


if __name__ == "__main__":
    main()
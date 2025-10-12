"""Pipeline para modelagem de transplante renal."""

from . import config, data, modeling, preprocessing, training
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

__all__ = [
    "config",
    "data",
    "modeling",
    "preprocessing",
    "training",
]
from pathlib import Path
import random
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(relative_or_abs: str | Path) -> Path:
    path = Path(relative_or_abs)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_config(config_path: str | Path) -> dict[str, Any]:
    full_path = resolve_path(config_path)
    with full_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
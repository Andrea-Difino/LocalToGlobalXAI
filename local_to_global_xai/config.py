import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

Device = Literal["cuda", "cpu"]


@dataclass(slots=True)
class AppConfig:

    seed: int = 42
    device: Device = "cpu"
    artifacts_dir: Path = Path("artifacts/")

    def resolve_device(self) -> None:
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int, device: str) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
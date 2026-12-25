import random
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np

DeviceMode = Literal["auto", "cuda", "cpu"]


@dataclass(frozen=True, slots=True)
class AppConfig:

    seed: int = 45
    device_mode: DeviceMode = "auto"
    artifacts_dir: Path = Path("artifacts")

    def resolve_device(self) -> str:
        import torch

        if self.device_mode == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"

        if self.device_mode.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"Hai richiesto '{self.device_mode}', ma CUDA non è disponibile. "
                "Imposta device_mode='auto' oppure 'cpu'."
            )
        return self.device_mode


def seed_everything(seed: int, device: str) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
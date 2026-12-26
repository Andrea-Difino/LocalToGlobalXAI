from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class NNConfig:
    n_in: int
    hidden_dim: int = 32
    dropout: float = 0.2
    num_classes: int = 2

class NN(nn.Module):

    def __init__(self, config: NNConfig):
        super().__init__()
        self.config = config

        self.net = nn.Sequential(
            nn.Linear(config.n_in, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes)
        )

    def forward(self, x):
        return self.net(x)

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
        **metadata: Any,
    ) -> Path:
        target = Path(checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        weights = state_dict if state_dict is not None else self.state_dict()
        cpu_weights = {k: v.detach().cpu().clone() for k, v in weights.items()}

        payload: dict[str, Any] = {
            "model_config": asdict(self.config),
            "state_dict": cpu_weights,
            **metadata,
        }
        torch.save(payload, target)
        return target

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        *,
        eval_mode: bool = True,
    ) -> tuple[Self, dict[str, Any]]:
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location=device,
            weights_only=True,
        )

        config = NNConfig(**checkpoint["model_config"])
        model = cls(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)

        if eval_mode:
            model.eval()

        metadata = {
            k: v
            for k, v in checkpoint.items()
            if k not in ("model_config", "state_dict")
        }
        return model, metadata
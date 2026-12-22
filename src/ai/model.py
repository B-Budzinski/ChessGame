"""Policy/value model config, checkpoint format, and checkpoint-backed predictor.

Importing this module does not import ``torch``: the network class lives in
``src.ai.network`` and is resolved on first use, so callers such as the game UI can
import from here and only pay for PyTorch once a checkpoint is actually loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ai.board_encoder import BOARD_TENSOR_SHAPE, ENCODING_VERSION

if TYPE_CHECKING:
    from src.ai.network import ChessSEResNet

CHECKPOINT_SCHEMA_VERSION: int = 1


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters of :class:`ChessSEResNet`."""

    channels: int = 128
    blocks: int = 6
    se_reduction: int = 8
    value_channels: int = 32
    value_hidden: int = 128

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.channels < self.se_reduction:
            raise ValueError(
                f"channels ({self.channels}) must be >= se_reduction ({self.se_reduction})"
            )


def __getattr__(name: str) -> Any:
    if name == "ChessSEResNet":
        from src.ai.network import ChessSEResNet

        return ChessSEResNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint onto the CPU, rejecting incompatible schema/encoding versions."""
    import torch

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a chess model checkpoint")
    for key, expected in (
        ("schema_version", CHECKPOINT_SCHEMA_VERSION),
        ("encoding_version", ENCODING_VERSION),
    ):
        if checkpoint.get(key) != expected:
            raise ValueError(
                f"Incompatible checkpoint {path}: {key}={checkpoint.get(key)!r}, "
                f"expected {expected}"
            )
    return checkpoint


class TorchPolicyValuePredictor:
    """:class:`~src.ai.adapter.PolicyValuePredictor` backed by a :class:`ChessSEResNet`."""

    def __init__(self, model: ChessSEResNet, device: str = "cpu") -> None:
        self.device = device
        self.model = model.to(device).eval()

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str = "cpu"
    ) -> TorchPolicyValuePredictor:
        """Rebuild the network described by a ``best.pt`` / ``last.pt`` checkpoint."""
        from src.ai.network import ChessSEResNet

        checkpoint = load_checkpoint(path)
        model = ChessSEResNet(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, device=device)

    def predict(self, board_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(4672,)`` policy logits and ``(3,)`` ``[Loss, Draw, Win]`` probabilities."""
        import torch

        board = np.asarray(board_tensor, dtype=np.float32)
        if board.shape != BOARD_TENSOR_SHAPE:
            raise ValueError(
                f"Expected board tensor of shape {BOARD_TENSOR_SHAPE}, got {board.shape}"
            )
        with torch.inference_mode():
            batch = torch.from_numpy(board[np.newaxis]).to(self.device)
            policy_logits, wdl_logits = self.model(batch)
            wdl_probs = torch.softmax(wdl_logits[0], dim=0)
            return policy_logits[0].cpu().numpy(), wdl_probs.cpu().numpy()

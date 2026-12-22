"""Squeeze-and-excitation residual policy/value network.

Imports ``torch`` eagerly; use ``src.ai.model`` for torch-free access.
"""
from __future__ import annotations

import torch
from torch import nn

from src.ai.board_encoder import NUM_BOARD_PLANES
from src.ai.model import ModelConfig
from src.ai.move_codec import NUM_ACTION_PLANES, VOCAB_SIZE


def _conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SqueezeExcitation(nn.Module):
    """Rescale channels by a gate computed from their board-wide averages."""

    def __init__(self, channels: int, reduction: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x.mean(dim=(2, 3)))[:, :, None, None]


class SEResidualBlock(nn.Module):
    def __init__(self, channels: int, se_reduction: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _conv_bn_relu(channels, channels, 3),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            SqueezeExcitation(channels, se_reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.body(x))


class ChessSEResNet(nn.Module):
    """Map ``(B, 18, 8, 8)`` boards to ``(B, 4672)`` policy and ``(B, 3)`` WDL logits."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = cfg = ModelConfig() if config is None else config
        self.trunk = nn.Sequential(
            _conv_bn_relu(NUM_BOARD_PLANES, cfg.channels, 3),
            *(SEResidualBlock(cfg.channels, cfg.se_reduction) for _ in range(cfg.blocks)),
        )
        self.policy_head = nn.Sequential(
            _conv_bn_relu(cfg.channels, cfg.channels, 3),
            nn.Conv2d(cfg.channels, NUM_ACTION_PLANES, kernel_size=1),
        )
        self.value_head = nn.Sequential(
            _conv_bn_relu(cfg.channels, cfg.value_channels, 1),
            nn.Flatten(),
            nn.Linear(cfg.value_channels * 64, cfg.value_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.value_hidden, 3),
        )

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(boards)
        # Flattening (73, 8, 8) yields the codec's plane * 64 + from_row * 8 + from_col.
        policy_logits = self.policy_head(features).reshape(-1, VOCAB_SIZE)
        return policy_logits, self.value_head(features)

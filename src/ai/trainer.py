"""Supervised policy/value training over memory-mapped shards.

Offline module: imports ``torch`` and MUST NOT be imported by runtime gameplay modules.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.ai.board_encoder import ENCODING_VERSION
from src.ai.dataset import PackedChessDataset
from src.ai.model import CHECKPOINT_SCHEMA_VERSION, ModelConfig, load_checkpoint
from src.ai.network import ChessSEResNet

logger = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class TrainerConfig:
    """Optimization hyperparameters."""

    epochs: int = 10
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    value_weight: float = 0.5
    warmup_fraction: float = 0.05
    grad_clip_norm: float = 1.0
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        if self.learning_rate <= 0.0 or self.grad_clip_norm <= 0.0:
            raise ValueError("learning_rate and grad_clip_norm must be > 0")
        if self.weight_decay < 0.0 or self.value_weight < 0.0:
            raise ValueError("weight_decay and value_weight must be >= 0")
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError("warmup_fraction must be in [0, 1)")


def select_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto`` to the best available accelerator: ``mps``, ``cuda``, then ``cpu``."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def warmup_cosine_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Learning-rate multiplier for 0-based ``step``: linear warmup, then cosine decay."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


class Trainer:
    """Train a :class:`ChessSEResNet`, writing ``best.pt`` and ``last.pt`` every epoch.

    ``best.pt`` has the lowest validation policy loss. ``last.pt`` additionally holds the
    optimizer state, so passing it as ``resume_from`` continues an interrupted run.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        output_dir: str | Path,
        config: TrainerConfig | None = None,
        model_config: ModelConfig | None = None,
        resume_from: str | Path | None = None,
        show_progress: bool = False,
    ) -> None:
        self.config = TrainerConfig() if config is None else config
        self.output_dir = Path(output_dir)
        self.show_progress = show_progress
        self.device = select_device(self.config.device)

        self.train_data = PackedChessDataset(dataset_dir, split="train")
        self.val_data = PackedChessDataset(dataset_dir, split="val")
        for dataset in (self.train_data, self.val_data):
            if len(dataset) == 0:
                raise ValueError(
                    f"Split {dataset.split!r} of {dataset_dir} is empty; "
                    "prepare a dataset with more games"
                )

        checkpoint = None if resume_from is None else load_checkpoint(resume_from)
        if checkpoint is not None:
            if "optimizer_state_dict" not in checkpoint:
                raise ValueError(f"{resume_from} has no optimizer state; resume from last.pt")
            saved_config = ModelConfig(**checkpoint["model_config"])
            if model_config is not None and model_config != saved_config:
                raise ValueError(
                    f"model_config {model_config} does not match checkpoint {saved_config}"
                )
            model_config = saved_config

        torch.manual_seed(self.config.seed)
        self.model = ChessSEResNet(model_config).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.epoch = 0
        self.best_val_policy_loss = math.inf
        if checkpoint is not None:
            self.model.load_state_dict(checkpoint["state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for group in self.optimizer.param_groups:
                group["weight_decay"] = self.config.weight_decay
            self.epoch = checkpoint["epoch"]
            self.best_val_policy_loss = checkpoint["best_val_policy_loss"]

    def train(self) -> list[dict[str, float]]:
        """Run the remaining epochs and return one metrics dict per epoch."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        history: list[dict[str, float]] = []
        while self.epoch < self.config.epochs:
            train_metrics = self._train_epoch()
            val_metrics = self.evaluate(self.val_data)
            self.epoch += 1

            is_best = val_metrics["policy_loss"] < self.best_val_policy_loss
            if is_best:
                self.best_val_policy_loss = val_metrics["policy_loss"]
            self._save("last.pt", val_metrics, resumable=True)
            if is_best:
                self._save("best.pt", val_metrics, resumable=False)

            metrics = {"epoch": self.epoch}
            metrics.update({f"train_{k}": v for k, v in train_metrics.items()})
            metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            history.append(metrics)
            logger.info(
                "epoch %d/%d %s%s",
                self.epoch,
                self.config.epochs,
                " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k != "epoch"),
                " (best)" if is_best else "",
            )
        return history

    def evaluate(self, dataset: PackedChessDataset) -> dict[str, float]:
        """Sample-weighted policy loss, value loss, and top-1/top-3 move accuracy."""
        self.model.eval()
        # Accumulated on the device: reading a value per batch would stall the GPU queue.
        totals = torch.zeros(4, device=self.device)
        with torch.inference_mode():
            for boards, actions, wdl in self._batches(dataset, np.arange(len(dataset))):
                policy_logits, wdl_logits = self.model(boards)
                top3 = policy_logits.topk(3, dim=1).indices
                hits = (top3 == actions[:, None]).float()
                totals += torch.stack(
                    [
                        F.cross_entropy(policy_logits, actions, reduction="sum"),
                        F.cross_entropy(wdl_logits, wdl, reduction="sum"),
                        hits[:, 0].sum(),
                        hits.sum(),
                    ]
                )
        means = (totals / len(dataset)).tolist()
        return dict(zip(("policy_loss", "value_loss", "top1", "top3"), means))

    def _train_epoch(self) -> dict[str, float]:
        cfg = self.config
        steps_per_epoch = math.ceil(len(self.train_data) / cfg.batch_size)
        total_steps = steps_per_epoch * cfg.epochs
        warmup_steps = int(total_steps * cfg.warmup_fraction)
        first_step = self.epoch * steps_per_epoch
        # Seeding by epoch gives a resumed run the same order as an uninterrupted one.
        order = np.random.default_rng([cfg.seed, self.epoch]).permutation(
            len(self.train_data)
        )

        self.model.train()
        totals = torch.zeros(2, device=self.device)
        batches = self._batches(self.train_data, order)
        if self.show_progress:
            from tqdm import tqdm

            batches = tqdm(batches, total=steps_per_epoch, desc=f"epoch {self.epoch + 1}")
        for step, (boards, actions, wdl) in enumerate(batches, start=first_step):
            factor = warmup_cosine_factor(step, total_steps, warmup_steps)
            for group in self.optimizer.param_groups:
                group["lr"] = cfg.learning_rate * factor

            policy_logits, wdl_logits = self.model(boards)
            policy_loss = F.cross_entropy(policy_logits, actions)
            value_loss = F.cross_entropy(wdl_logits, wdl)
            loss = policy_loss + cfg.value_weight * value_loss

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip_norm)
            self.optimizer.step()
            totals += torch.stack([policy_loss, value_loss]).detach() * len(actions)

        policy_mean, value_mean = (totals / len(self.train_data)).tolist()
        joint = policy_mean + cfg.value_weight * value_mean
        if not math.isfinite(joint):
            raise RuntimeError(f"Training diverged in epoch {self.epoch + 1}: loss={joint}")
        return {"loss": joint, "policy_loss": policy_mean, "value_loss": value_mean}

    def _batches(self, dataset: PackedChessDataset, order: np.ndarray) -> Iterator[Batch]:
        for start in range(0, len(order), self.config.batch_size):
            batch = dataset.get_batch_tensors(order[start : start + self.config.batch_size])
            boards, actions, wdl = (tensor.to(self.device) for tensor in batch)
            yield boards, actions, wdl

    def _save(self, name: str, val_metrics: dict[str, float], resumable: bool) -> None:
        checkpoint: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "encoding_version": ENCODING_VERSION,
            "model_config": asdict(self.model.config),
            "state_dict": self.model.state_dict(),
            "epoch": self.epoch,
            "val_metrics": val_metrics,
            "train_config": asdict(self.config),
            "dataset_filters": self.train_data.manifest.get("filters", {}),
        }
        if resumable:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()
            checkpoint["best_val_policy_loss"] = self.best_val_policy_loss
        # Replace atomically so an interrupted save cannot destroy the previous checkpoint.
        tmp_path = self.output_dir / f"{name}.tmp"
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, self.output_dir / name)

#!/usr/bin/env python3
"""CLI entry point for training the policy/value network on prepared shards."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.model import ModelConfig
from src.ai.trainer import Trainer, TrainerConfig


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = TrainerConfig()
    parser = argparse.ArgumentParser(
        description="Train the SE-ResNet policy/value model on shards from prepare_dataset.py.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir", type=Path, required=True, help="Directory holding manifest.json."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Where best.pt and last.pt are written."
    )
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Total epochs.")
    parser.add_argument(
        "--batch-size", type=int, default=defaults.batch_size, help="Positions per step."
    )
    parser.add_argument(
        "--lr", type=float, default=defaults.learning_rate, help="Peak learning rate."
    )
    parser.add_argument(
        "--weight-decay", type=float, default=defaults.weight_decay, help="AdamW weight decay."
    )
    parser.add_argument(
        "--value-weight",
        type=float,
        default=defaults.value_weight,
        help="Weight of the win/draw/loss term in the joint loss.",
    )
    parser.add_argument(
        "--warmup-fraction",
        type=float,
        default=defaults.warmup_fraction,
        help="Share of all steps spent on linear warmup.",
    )
    parser.add_argument(
        "--grad-clip-norm", type=float, default=defaults.grad_clip_norm, help="Max gradient norm."
    )
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Random seed.")
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default=defaults.device,
        help="auto picks mps, then cuda, then cpu.",
    )
    parser.add_argument(
        "--channels", type=int, help=f"Trunk width (new models: {ModelConfig.channels})."
    )
    parser.add_argument(
        "--blocks", type=int, help=f"Residual blocks (new models: {ModelConfig.blocks})."
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Continue from this last.pt; its architecture is reused.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    architecture = {
        name: value
        for name, value in (("channels", args.channels), ("blocks", args.blocks))
        if value is not None
    }
    if args.resume and architecture:
        parser.error("--channels/--blocks cannot be combined with --resume")

    trainer = Trainer(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        config=TrainerConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            value_weight=args.value_weight,
            warmup_fraction=args.warmup_fraction,
            grad_clip_norm=args.grad_clip_norm,
            seed=args.seed,
            device=args.device,
        ),
        model_config=None if args.resume else ModelConfig(**architecture),
        resume_from=args.resume,
        show_progress=sys.stderr.isatty(),
    )
    logging.info(
        "training on %s: %d train / %d val positions",
        trainer.device,
        len(trainer.train_data),
        len(trainer.val_data),
    )
    if not trainer.train():
        logging.info("nothing to do: checkpoint already has %d epochs", trainer.epoch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

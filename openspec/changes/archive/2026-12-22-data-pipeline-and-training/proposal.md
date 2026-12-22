# Proposal

## Why

With engine parity (`engine-rule-and-parity-fixes`) and canonical board/move encoding (`board-and-move-encoding`) defined, we need an end-to-end data ingestion and local training pipeline that distills real `1000–1500` Elo human Lichess games into a compact policy-and-value neural checkpoint trainable in under two hours on Apple Silicon (`mps`) without requiring tens of gigabytes of uncompressed PGN storage.

## What Changes

- **Streaming Lichess `.pgn.zst` dataset builder**: Add an offline dataset pipeline (`scripts/prepare_dataset.py` + `src/ai/dataset.py`) that streams compressed `.pgn.zst` archives (from local disk or HTTP URL), filters for standard `1000–1500` Elo non-bullet human games while skipping ultra-low-clock scrambles, partitions deterministically at the **game level** into `train`/`val`/`test` splits, and writes compact memory-mapped binary shards using the 137-byte packed board format alongside canonical `(4,672)` move targets and 3-way `Win/Draw/Loss` outcomes.
- **Compact SE-ResNet policy-value architecture & runtime predictor**: Add a PyTorch Squeeze-and-Excitation Residual CNN (`src/ai/model.py`, default 6 blocks $\times$ 128 channels, ~1.9M parameters) with a spatial `Conv2d(..., 73, 1)` policy head (`4,672` logits) and a 3-way `WDL` value head, paired with a checkpoint-loading `TorchPolicyValuePredictor` implementing `PolicyValuePredictor` for runtime and offline evaluation.
- **Local Apple Silicon (`mps`) supervised training CLI**: Add a reproducible training loop (`scripts/train.py` + `src/ai/trainer.py`) with automatic `mps`/`cuda`/`cpu` device selection, memory-mapped `Dataset` streaming, joint policy + WDL cross-entropy loss, AdamW + cosine learning-rate schedule, validation metrics (`top-1`/`top-3` human move match, policy loss, WDL loss), resumable checkpoints, and self-describing `.pt` model artifacts.

## Capabilities

### New Capabilities
- `lichess-dataset-pipeline`: Streaming ingestion, rating/time-control/clock-scramble filtering, leak-free game-level splitting, and compact memory-mapped shard generation from Lichess PGN archives.
- `policy-value-training`: Dual-head SE-ResNet architecture, local `mps`/CPU/CUDA supervised training and checkpointing, and checkpoint-backed predictor loading for inference.

### Modified Capabilities
<!-- None -->

## Impact

- **Prerequisites**: Builds on `board-and-move-encoding` (`encode_chess_board`, `pack_board_tensors`/`unpack_board_tensors`, `encode_uci_move`, `PolicyValuePredictor`).
- **New modules & scripts**: `src/ai/dataset.py`, `src/ai/model.py`, `src/ai/trainer.py`, `scripts/prepare_dataset.py`, `scripts/train.py`.
- **Dependencies & git hygiene**: Promotes `torch>=2.5` to runtime `dependencies` (or keeps `torch` required for AI checkpoint inference while preserving human-vs-human fallback if absent; see `design.md`) and adds `data/` and `checkpoints/` to `.gitignore`.
- **Tests**: New `tests/test_dataset_pipeline.py` (using synthetic `.pgn.zst` fixtures) and `tests/test_model_and_trainer.py` (forward-pass shape checks, overfit-tiny-batch convergence smoke test, and checkpoint round-trip via `ChessAIAdapter`).

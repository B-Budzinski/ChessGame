# Tasks

## 1. Dependencies & Git Ignore Setup

- [x] 1.1 Promote `torch>=2.5` into `[project].dependencies` in `pyproject.toml`, refresh `uv.lock`, add `data/` and `checkpoints/` to `.gitignore`, and verify `uv sync --group train` succeeds and `git check-ignore data/ checkpoints/` matches both paths

## 2. Streaming Lichess `.pgn.zst` Ingestion & Shard Builder

- [x] 2.1 Implement header-first `.pgn` / `.pgn.zst` streaming (local path and HTTP URL), Elo/time-control/clock-scramble filters, deterministic `blake2b` game-level `train`/`val`/`test` routing, and sharded `.npy` + `manifest.json` writer in `src/ai/dataset.py`, verifying Elo/bullet rejection, `< 15s` clock filtering, active-turn WDL label flipping, and zero cross-split game leakage on synthetic `.pgn.zst` fixtures via `pytest tests/test_dataset_pipeline.py`
- [x] 2.2 Implement memory-mapped `PackedChessDataset` (with batched `__getitems__` unpacking via `unpack_board_tensors`) in `src/ai/dataset.py` and CLI entry point `scripts/prepare_dataset.py` (with `--input`, `--output-dir`, `--min-elo`, `--max-elo`, `--min-base-seconds`, `--max-positions`), verifying CLI execution and DataLoader batch shapes on a fixture archive via `pytest tests/test_dataset_pipeline.py` and `README.md` usage docs

## 3. Dual-Head SE-ResNet Model & Checkpoint Predictor

- [x] 3.1 Implement `ChessSEResNet` (`(B, 18, 8, 8) -> policy (B, 4672), wdl (B, 3)`) and `TorchPolicyValuePredictor` (with `from_checkpoint`, encoding-version check, and lazy `torch` import) in `src/ai/model.py`, verifying parameter count, output shapes, finiteness, and `ChessAIAdapter` legal move selection via `pytest tests/test_model_and_trainer.py`

## 4. Local `mps`/CPU/CUDA Supervised Trainer & End-to-End Integration

- [x] 4.1 Implement `Trainer` (auto `mps`/`cuda`/`cpu` selection, joint policy + weighted WDL cross-entropy loss, AdamW + warmup/cosine schedule, `grad_clip_norm`, validation `top-1`/`top-3` move accuracy, and `best.pt`/`last.pt` checkpointing) in `src/ai/trainer.py` and CLI `scripts/train.py`, documenting training commands in `README.md` and verifying monotonic loss reduction on a seeded synthetic dataset via `pytest tests/test_model_and_trainer.py`
- [x] 4.2 Run an end-to-end integration test (`prepare_dataset` on a synthetic `.pgn.zst` $\rightarrow$ `Trainer` for 3 epochs $\rightarrow$ `TorchPolicyValuePredictor.from_checkpoint("best.pt")` $\rightarrow$ `ChessAIAdapter.select_move(GameState())`) in `tests/test_training_e2e.py` and verify the full `pytest` suite passes

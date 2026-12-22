# Proposal

## Why

Training loss alone cannot tell us whether a checkpoint plays cohesive `1000–1500` Elo chess or collapses into repetitive openings, tactical blind spots, or illegal runtime transitions. Before wiring a model into the Pygame UI, we need an offline evaluation and match-arena CLI that measures held-out human move-matching accuracy, value calibration across game phases, and empirical playing strength (Elo with confidence intervals) against built-in baselines, prior checkpoints, and optional calibrated UCI engines such as Stockfish.

## What Changes

- **Held-out test-set human similarity & calibration evaluator**: Add batched evaluation over `test` shards computing legal-move-masked `top-1`/`top-3`/`top-5` human move-matching accuracy, masked policy negative log-likelihood, and 3-way `Win/Draw/Loss` Brier score and accuracy segmented by game phase (`opening`, `middlegame`, `endgame`).
- **Color-balanced match arena & Elo estimator**: Add an offline match runner (`src/ai/arena.py` + `scripts/evaluate_model.py`) that plays paired White/Black games from a diverse balanced opening book using our runtime `GameState` + `ChessAIAdapter` stack against built-in baselines (`random`, `greedy-material`), another model checkpoint, or an external UCI binary (e.g., Stockfish with `UCI_LimitStrength` / `UCI_Elo`).
- **Structured reporting & PGN export**: Emit a concise terminal summary table, machine-readable JSON metrics report (including estimated Elo delta and 95% confidence bounds), and optional PGN game archive so played games can be reviewed on Lichess or locally.

## Capabilities

### New Capabilities
- `model-benchmarking-and-arena`: Held-out masked move-accuracy and WDL calibration benchmarking, color-balanced multi-opponent match execution with Elo confidence estimation, and PGN/JSON evaluation reporting.

### Modified Capabilities
<!-- None -->

## Impact

- **Prerequisites**: Builds on `engine-rule-and-parity-fixes` (`GameState`), `board-and-move-encoding` (`ChessAIAdapter`, `build_chess_legal_mask`), and `data-pipeline-and-training` (`PackedChessDataset`, `TorchPolicyValuePredictor`).
- **New modules & scripts**: `src/ai/eval_metrics.py`, `src/ai/arena.py`, `scripts/evaluate_model.py`.
- **Dependencies**: Uses existing `train` group (`torch`, `numpy`, `chess`, `tqdm`); external Stockfish binary is optional and auto-detected via `--uci-engine` / `PATH` with graceful skip when absent.
- **Tests**: New `tests/test_eval_metrics.py` and `tests/test_arena.py`.

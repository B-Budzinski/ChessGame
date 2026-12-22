# Tasks

## 1. Held-Out Test-Split Human Similarity & Calibration Metrics

- [x] 1.1 Implement canonical `chess.Board` reconstruction from `(18, 8, 8)` tensors, phase classification (`opening`/`middlegame`/`endgame`), and batched legal-masked `top-1`/`top-3`/`top-5` move accuracy, masked policy NLL, and WDL accuracy + Brier score calculation in `src/ai/eval_metrics.py`, verifying masked vs. unmasked behavior and Brier bounds on synthetic shards via `pytest tests/test_eval_metrics.py`

## 2. Color-Balanced Match Arena, Opponents & Elo Confidence Intervals

- [x] 2.1 Implement `ArenaOpponent` implementations (`RandomOpponent`, `GreedyMaterialOpponent`, `CheckpointOpponent`, and optional `UCIEngineOpponent` supporting `UCI_LimitStrength`/`UCI_Elo`/`nodes`), balanced 25-line opening book, and paired-color `GameState` + `ChessAIAdapter` match loop with PGN recording in `src/ai/arena.py`, verifying color alternation, zero illegal moves, PGN validity, and graceful missing-UCI handling via `pytest tests/test_arena.py`
- [x] 2.2 Implement continuity-corrected logistic Elo difference + 95% confidence interval calculation in `src/ai/arena.py` and verify finite bounds across `100%` sweeps, `50%` ties, and mixed W/D/L tallies via `pytest tests/test_arena.py`

## 3. Unified Offline Evaluation CLI & End-to-End Verification

- [x] 3.1 Implement `scripts/evaluate_model.py` combining held-out `test`-split evaluation and arena match execution with terminal table output, `--output-json`, and `--output-pgn` flags, document evaluation commands in `README.md`, and verify end-to-end CLI execution against a fixture checkpoint and `RandomOpponent`/`GreedyMaterialOpponent` via `pytest tests/test_arena.py`

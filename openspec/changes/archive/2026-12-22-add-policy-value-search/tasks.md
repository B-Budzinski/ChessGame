# Tasks

## 1. Search

- [x] 1.0 Move turn and game-ending logs from `GameState` to the game, and verify with a test that an AI turn logs only the move played, and that a finished game logs its ending once
- [x] 1.1 Implement the PUCT search in `src/ai/search.py` over `GameState`, with win/draw/loss backup, exact scores for finished positions and a cancellation check, and verify with stub predictors in `tests/test_search.py`: budget limit, unchanged caller state, sign handling for both colors, never choosing a move found to allow mate (both colors, and when every move does), preferring a won ending over a draw, repetition from game history, and cancellation
- [x] 1.2 Connect it to `ChessAIAdapter` with a `simulations` setting that samples from visit counts, and verify that `0` reproduces current moves for fixed seeds, temperature `0` returns the most visited move that is not lost, and mate in one skips the search

## 2. Game

- [x] 2.1 Pass the starting FEN and move list to the AI worker, stop obsolete searches early, and add `--simulations` to `main.py` with README docs; verify in `tests/test_async_ai_gameplay.py` that undo, Escape and quit stop a gated long search and that the next AI move starts promptly
- [x] 2.2 Measure time per move at 50 and 200 simulations and the longest frame during a search, and verify they stay within 1.5 s per move and 50 ms of work per frame, excluding the frame-rate cap's wait, on the M3 Pro

## 3. Evaluation

- [x] 3.1 Add `--workers` to `scripts/evaluate_model.py` and verify in `tests/test_arena.py` that 1 and 4 workers give identical games against a built-in opponent, and that a failing worker leaves no processes behind and keeps finished games
- [x] 3.2 Add `--simulations` for matches and held-out move matching, record it in the JSON report, document it in `README.md`, and verify with tests on a tiny checkpoint and synthetic shards

## 4. Integration

- [x] 4.1 With the current checkpoint, play 200 games at 200 simulations against Stockfish at `UCI_Elo` 2000 and 100 games at 50 simulations against 1700, and report scores with 95% ranges; investigate before finishing if 200 simulations score below 40%
  - Result: 33.3% (27-40%) at 200 simulations and 43.5% (34-53%) at 50. The 40% threshold was missed and investigated; see "Measured strength" in `design.md`. The user accepted the result on 2026-12-22.
- [x] 4.2 Compare top-1 human move matching at 0, 50 and 200 simulations on the same 2,000 test positions and report it; investigate before finishing if 200 simulations lose more than 5 percentage points
- [x] 4.3 Verify the full test suite passes

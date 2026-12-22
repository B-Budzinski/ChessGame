# Proposal

## Why

The model plays on intuition alone and ignores its own estimate of who is winning. A throwaway prototype that used both heads in a tree search lifted the current checkpoint from about 1330 to about 1980 (95% range 1921-2044) on Stockfish's scale with 200 simulations per move, without retraining. Its top choice still matched human moves about as often (46.5% against 47.6% on 1,000 held-out positions). The prototype counted too many draws, so its rating is too high: the finished code measures about 1880 (1828-1930).

## What Changes

- Add an optional tree search that looks ahead using the network's move probabilities and win/draw/loss estimate. The number of simulations sets how far it looks; zero keeps today's behavior.
- Choose the final move by sampling from the search's visit counts, so play stays varied and close to what people choose.
- Add `--simulations` to the game and to `scripts/evaluate_model.py`, for both matches and human move matching.
- Add `--workers` to `scripts/evaluate_model.py` to play match games in parallel, because games with search are many times slower.

## Capabilities

### New Capabilities

- `policy-value-search`: choosing a move by looking ahead with the policy and value estimates, within a fixed simulation budget.

### Modified Capabilities

- `async-ai-gameplay`: undo and Escape stop a running search promptly.
- `model-benchmarking-and-arena`: evaluation with search, and parallel match games.

## Impact

- New `src/ai/search.py` and `tests/test_search.py`; changes to `src/ai/game_controller.py`, `src/ai/arena.py`, `src/ai/eval_metrics.py`, `scripts/evaluate_model.py`, `main.py` and `README.md`.
- `src/game_engine.py` no longer logs moves and endings; `main.py` logs the ones actually played.
- No new dependencies, and no change to checkpoints or datasets.
- Builds on `add-mate-in-one-check`.

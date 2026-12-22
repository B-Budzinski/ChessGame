# Design

## Context

`ChessAIAdapter.select_move` masks illegal moves and samples from the policy without looking at what a move does. `GameState.makeMove` already refreshes `checkmate`, and one make/undo pair takes about 0.2 ms.

## Goals / Non-Goals

**Goals:** never miss a mate in one, in the game or in the arena.

**Non-Goals:** avoiding blunders, finding longer mates, or stopping the opponent's mate. `add-policy-value-search` covers looking ahead.

## Decisions

### 1. Check inside `ChessAIAdapter.select_move`
- **Choice**: make and undo each legal move on the given `GameState` and collect those that set `checkmate`. If there are any, choose the one with the highest logit; otherwise sample as today.
- **Rationale**: the game and arena share this path, so measured strength matches what players meet. Even 60 legal moves cost about 12 ms.
- **Alternative**: raise the logits of mating moves. Rejected because sampling could still miss them.

### 2. No option to turn it off
- **Rationale**: nobody has asked for an AI that misses mate in one, and `z` still takes a move back.

### 3. Reported probability
- `AIMoveDecision.probability` is `1.0` for a forced mate. `wdl_probs` stays the network's estimate.

## Risks / Trade-offs

- [Exploring moves could corrupt the caller's game state] → a test compares FEN, move log, clocks and terminal flags before and after selection.
- [It makes the model slightly stronger] → a throwaway prototype scored 56.8% against Stockfish 1320 over 200 games, versus 54.0% without the check. The difference is within the noise and stays inside the 1000-1500 target.

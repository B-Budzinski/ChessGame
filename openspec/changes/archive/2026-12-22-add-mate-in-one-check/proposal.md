# Proposal

## Why

The trained model often fails to finish won games: in 120 analysed games against Stockfish 19 at `UCI_Elo` 1320, it had a mate in one 118 times and missed 61 of them. This looks broken rather than human, and the levels that play without search will keep the flaw.

## What Changes

- When a legal move gives checkmate, the AI always plays it, whatever the policy or temperature says.
- All other move selection is unchanged. Ordinary blunders stay, because they are part of playing like a person.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `move-action-codec`: masked policy move selection gains an exception for immediate checkmate.

## Impact

- `src/ai/adapter.py` and `tests/test_inference_adapter.py`. The game and the match arena both pick it up through `ChessAIAdapter`.
- No new dependencies, retraining, or checkpoint format change.

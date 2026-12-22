# Tasks

## 1. Mate-in-one selection

- [ ] 1.1 Make `ChessAIAdapter.select_move` return the highest-logit checkmating move when one is legal, and verify with tests in `tests/test_inference_adapter.py` covering White and Black, a mating promotion, several mates, temperatures `0.0` and `0.5`, a stalemating move that must not count as mate, and an unchanged `GameState` afterwards

## 2. Integration

- [ ] 2.1 Play 200 games against Stockfish at `UCI_Elo` 1320 (temperature 0.5, seeds 1-4, 50 games each) and verify from the PGNs that the model never misses a mate in one; report the score next to the 54.0% baseline
- [ ] 2.2 Verify the full test suite passes

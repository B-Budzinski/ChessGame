# Proposal

## Why

Training a supervised neural network offline with `python-chess` while playing against it at runtime inside our custom `GameState` requires exact rule parity between the two engines. Currently, `GameState` and `MoveValidator` have rule gaps in castling rights/checks, en-passant king-safety simulation, attack detection, promotion move enumeration, draw detection, and undo state restoration that cause legal move masks and terminal game states to diverge from standard FIDE/`python-chess` rules (and bloat `app.log` during move generation).

## What Changes

- **Granular castling rights & legality**: Replace per-color boolean castling flags (`white_can_castle`, `black_can_castle`) with four independent flags (`wks`, `wqs`, `bks`, `bqs`), validate full rook-to-king path clearance on queenside castling (`b1`/`b8`), and forbid castling out of check or through attacked transit squares (`d1`/`f1`, `d8`/`f8`). (**BREAKING** internal `CastlingRights` attribute signature).
- **Accurate square attack & king-safety simulation**: Replace `MoveValidator`-based `is_square_under_attack` checks (which conflate non-capturing pawn pushes and castling with square attacks) with dedicated piece-attack detection, and ensure `would_move_cause_check` simulates full move effects—including removing the captured pawn during en passant and handling promotions—before checking king safety.
- **Explicit promotion enumeration & UCI notation**: Expand `get_all_possible_moves()` to emit all four legal promotion `Move` candidates (`Q`, `R`, `B`, `N`) with `promotedPiece` populated, extend `Move.getChessNotation()` to emit standard 5-character UCI strings for promotions (e.g., `e7e8q`, `e7e8n`), and keep human two-click UI promotion dialog flow backward-compatible.
- **FIDE draw rules & complete undo restoration**: Add 50-move rule (`halfmove_clock >= 100`), threefold repetition, and insufficient material draw tracking to `GameState` (plus draw status text in `UIRenderer`), and update `undoMove()` to deterministically restore clocks, repetition history, and check/checkmate/stalemate/draw flags.
- **FEN serialization & move-generation hygiene**: Add `GameState.from_fen()` and `GameState.to_fen()` for deterministic state setup/comparison, generate piece-specific candidate targets instead of scanning all 4,096 square pairs per turn, and remove hot-path per-square `DEBUG` log spam.
- **Automated `python-chess` parity test suite**: Add `pytest` unit tests for tactical edge cases (Kiwipete, horizontal en-passant pins, castling restrictions, promotions, draws, undo) and randomized multi-game fuzz parity tests comparing legal UCI move sets and terminal states against `python-chess`.

## Capabilities

### New Capabilities
- `chess-rules-engine`: Core FIDE chess state representation, piece-specific legal move generation and validation, attack/check detection, UCI move notation, FEN import/export, terminal game state detection (checkmate, stalemate, 50-move, threefold repetition, insufficient material), and full undo state restoration.
- `engine-parity-verification`: Automated verification suite asserting exact legal move set, FEN state transition, undo invariance, and terminal outcome parity between `GameState` and `python-chess`.

### Modified Capabilities
<!-- None — initial OpenSpec baseline for ChessGame -->

## Impact

- **Core engine modules**: `src/game_engine.py`, `src/move_validation.py`, `src/moves.py`, `src/constants.py`.
- **UI & entry point**: `main.py` (preserve interactive promotion dialog flow and block moves after draw termination) and `src/ui_renderer.py` (render draw status banner alongside checkmate/stalemate).
- **Testing & dependencies**: New `tests/` suite using `pytest` and `chess` (`python-chess`, as a test/verification dependency; runtime Pygame gameplay remains independent of `python-chess`).

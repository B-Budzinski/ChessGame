# Tasks

## 1. FEN Serialization & Square-Attack / Pin Simulation

- [ ] 1.1 Add six-field `GameState.from_fen(fen)` and `GameState.to_fen()` in `src/game_engine.py` (including halfmove clock and fullmove number fields) and verify with `pytest tests/test_fen.py` round-trip tests on starting, midgame, en-passant, and promotion FENs
- [ ] 1.2 Replace `MoveValidator`-delegated `GameState.is_square_under_attack` in `src/game_engine.py` with outward ray/offset attack detection (orthogonal `R/Q`, diagonal `B/Q`, knight, 1-step king, and pawn capture diagonals) and verify with unit tests in `tests/test_attacks_and_pins.py` covering squares directly in front of pawns, empty pawn capture diagonals, and 2-square king offsets
- [ ] 1.3 Update `GameState.would_move_cause_check` in `src/game_engine.py` to simulate full board effects (en-passant captured pawn removal, castling rook movement, and default Queen fallback for unset `promotedPiece`) and verify with `pytest tests/test_attacks_and_pins.py` on horizontal en-passant rook-pin FENs and en-passant capture of a checking pawn

## 2. Granular Castling Rights & Castling Legality

- [ ] 2.1 Refactor `CastlingRights` in `src/game_engine.py` to track `wks`, `wqs`, `bks`, and `bqs` independently (with `.copy()` and rook-move / rook-capture / king-move updates + undo restoration) and verify rights transitions and undo behavior in `tests/test_castling.py`
- [ ] 2.2 Update `KingMoveValidator.validate` (`src/move_validation.py`) and `GameState.checkMoveValidity` (`src/game_engine.py`) to check full king-to-rook square emptiness (including `b1`/`b8` on queenside) and reject castling out of check or through attacked transit squares (`d1`/`f1`, `d8`/`f8`), verifying all scenarios via `pytest tests/test_castling.py`

## 3. Promotion Enumeration, UCI Notation & Candidate Generation

- [ ] 3.1 Add optional `promotedPiece` parameter to `Move.__init__` and update `Move.getChessNotation()` in `src/moves.py` to output 5-character UCI strings (`e7e8q`, `e7e8r`, `e7e8b`, `e7e8n`) for promotions while keeping non-promotion 4-character UCI unchanged, verifying with `pytest tests/test_promotions_and_movegen.py`
- [ ] 3.2 Replace the $64 \times 64$ scan in `GameState.get_all_possible_moves()` (`src/game_engine.py`) with piece-specific candidate target generation that emits all four promotion `Move` options (`Q`, `R`, `B`, `N`), remove per-square hot-path `log.debug()` calls in `src/move_validation.py` and `src/game_engine.py`, and verify candidate counts, pre-dialog two-click human promotion compatibility, and defensive Queen fallback in `makeMove()` via `pytest tests/test_promotions_and_movegen.py`

## 4. FIDE Draw Detection, Undo Invariance & Pygame Terminal Guards

- [ ] 4.1 Implement `halfmoveClock`, `fullmoveNumber`, canonical repetition key counting (including en-passant only when legally capturable), and automatic draw detection (`draw` + `drawReason` for stalemate, 50-move rule, threefold repetition, and insufficient material) in `src/game_engine.py`, verifying each draw condition with `pytest tests/test_draws_and_undo.py`
- [ ] 4.2 Update `GameState.undoMove()` in `src/game_engine.py` to restore clocks, repetition counts, and `in_check`/`checkmate`/`stalemate`/`draw`/`drawReason` flags, verifying multi-step undo from checkmate and draw states via `pytest tests/test_draws_and_undo.py`
- [ ] 4.3 Render draw status messages in `src/ui_renderer.py` and guard human click-move execution when `gs.checkmate or gs.stalemate or gs.draw` (while keeping `'z'` undo active) in `main.py`, verifying with a headless `SDL_VIDEODRIVER=dummy` Pygame smoke test in `tests/test_ui_terminal_states.py`

## 5. End-to-End `python-chess` Parity Verification

- [ ] 5.1 Create `tests/test_engine_parity.py` comparing `GameState` legal UCI move sets and check/terminal flags against `python-chess` (`claim_draw=True`) across a curated tactical FEN suite (Kiwipete, en-passant pins, castling edge cases, promotions, double checks, insufficient material, 50-move boundary) and verify `pytest tests/test_engine_parity.py` passes
- [ ] 5.2 Add a seeded multi-game fuzz test ($\ge 100$ randomized games plus periodic multi-ply `undoMove()` rollback checks) in `tests/test_engine_parity.py` asserting 100% ply-by-ply legal move set, FEN field, and game-over parity against `python-chess`, and verify the full `pytest` suite passes cleanly

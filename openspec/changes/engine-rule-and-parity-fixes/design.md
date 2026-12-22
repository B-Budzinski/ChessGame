# Design

## Context

See `proposal.md` for motivation. Today `ChessGame` separates board state (`src/game_engine.py`), piece movement geometry (`src/move_validation.py`), move representation (`src/moves.py`), and Pygame event/render handling (`main.py`, `src/ui_renderer.py`). Two architectural constraints shape this change:

1. **Zero `python-chess` dependency at runtime**: `src/` and `main.py` must remain pure custom Python + Pygame; `python-chess` (`chess`) is permitted only inside `tests/` (and future offline training scripts).
2. **UI backward compatibility**: `main.py` constructs `Move(startSq, endSq, gs)` from two mouse clicks, calls `gs.checkMoveValidity(move)`, and—if `move.isPawnPromotion`—opens `ui_renderer.show_promotion_dialog()` to assign `move.promotedPiece` before calling `gs.makeMove(move)`.

## Goals / Non-Goals

**Goals:**
- Achieve 100% legal UCI move-set and terminal-state parity with `python-chess` (`claim_draw=True` semantics for 50-move and threefold repetition).
- Reduce per-ply legal move enumeration overhead so 100+ full random fuzz games complete in a few seconds under `pytest` without bloating `app.log`.
- Preserve existing interactive human-vs-human Pygame controls (`click-to-move`, promotion dialog, `'z'` undo).

**Non-Goals:**
- Bitboard or Cython/Rust rewrite of `GameState` (single-ply inference + parity testing only needs clean Python ray/offset generation, not deep alpha-beta search).
- Board-to-tensor neural network encoding, AI inference integration, or Pygame start-menu UI (covered in subsequent milestones).
- Chess960 / Fischer Random castling rules.

## Decisions

### 1. Outward geometric lookup for `is_square_under_attack`
- **Choice**: Implement `is_square_under_attack(row, col, by_white)` by probing outward from `(row, col)` along 4 orthogonal rays (`R`/`Q`), 4 diagonal rays (`B`/`Q`), 8 knight offsets (`N`), 8 adjacent king squares (`K`), and the 2 attacker-color pawn capture diagonals (`p`).
- **Rationale**: The current implementation loops over all 64 squares, allocates `Move((r, c), (row, col), self)`, and delegates to `MoveValidator.validate()`. That produces two rule bugs—pawns appear to "attack" empty squares straight ahead while failing to "attack" empty diagonal squares, and unmoved kings appear to "attack" castling destination squares two files away—while also triggering recursive state checks and heavy object allocation. Outward geometric lookup is $O(1)$ bounded (at most ~35 square lookups) and side-effect free.
- **Alternatives considered**: Patching `PawnMoveValidator` and `KingMoveValidator` with an `attack_only=True` flag. Rejected because it couples square-attack geometry to stateful move metadata (`isPawnPromotion`, `isEnPassant`, `isCastling`) and keeps $O(64)$ `Move` object allocations per check query.

### 2. Four-flag `CastlingRights` and split castling validation
- **Choice**: Replace `CastlingRights(white_can_castle, black_can_castle)` with `CastlingRights(wks=True, wqs=True, bks=True, bqs=True)` (plus `.copy()` and `.to_fen()`). Validate static board prerequisites in `KingMoveValidator` (unmoved king/rook coordinates, corresponding right enabled, and all intermediate squares between king and rook empty—specifically cols `5, 6` kingside and cols `1, 2, 3` queenside). Validate check constraints in `GameState.checkMoveValidity` (`not is_in_check()` and transit square `(startRow, startCol ± 1)` not under opponent attack, plus destination safety via `would_move_cause_check`).
- **Rationale**: Keeps `MoveValidator` focused on board occupancy/rights while `GameState` owns king-safety queries, eliminating any risk of mutual recursion between `KingMoveValidator` and `is_square_under_attack`.
- **Alternatives considered**: Putting `is_square_under_attack` calls directly inside `KingMoveValidator.validate()`. Works once Decision 1 removes validator recursion, but splitting static geometry vs. king-safety matches how all other pieces are validated (`validator.validate(move) and not self.would_move_cause_check(move)`).

### 3. Complete board simulation in `would_move_cause_check`
- **Choice**: Update `would_move_cause_check(move)` to simulate en-passant pawn removal (`board[enPassantCaptureRow][enPassantCaptureCol] = Square.EMPTY`), castling rook relocation, and promotion piece placement (falling back to `wQ`/`bQ` if `move.promotedPiece is None` during pre-dialog UI validation), then restore only modified cells (or board snapshot) after `is_in_check()`.
- **Rationale**: Fixes horizontal rook/queen pin discovery across double-vacated en-passant ranks (e.g., Kiwipete / FEN `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1`) and allows legal en-passant captures of a checking pawn.

### 4. Explicit 4-piece promotion enumeration with backward-compatible UI constructor
- **Choice**: Add optional `promotedPiece: Optional[Square] = None` to `Move.__init__`. In `get_all_possible_moves()`, whenever a candidate pawn move reaches rank 8 (row 0) or rank 1 (row 7) and is legal, emit four `Move` instances for `(Q, R, B, N)` in deterministic order. Update `Move.getChessNotation()` to append lowercase piece letter (`q`, `r`, `b`, `n`) when `isPawnPromotion` is `True` (defaulting to `'q'` if `promotedPiece` is unset). In `makeMove()`, defensively default `promotedPiece` to `wQ`/`bQ` if still `None`.
- **Rationale**: Gives AI policy masking and `python-chess` parity tests a 1-to-1 `Move <-> UCI` bijection (`e7e8q`..`e7e8n`), while `main.py`'s two-click human flow (`Move(clicks[0], clicks[1], gs)` -> validate -> `show_promotion_dialog` -> `makeMove`) continues working unchanged.
- **Alternatives considered**: Requiring `promotedPiece` at `Move` construction time everywhere. Rejected because in `main.py` the user chooses the promotion piece *after* the engine confirms the pawn move itself is legal.

### 5. Piece-specific candidate generation & log-level hygiene
- **Choice**: Replace the $64 \times 64$ double loop in `get_all_possible_moves()` with a piece-aware candidate generator (`_get_piece_candidate_targets(r, c, piece)`) yielding only reachable rays/offsets per piece, then validating king safety. Demote or remove per-candidate `log.debug()` calls inside `MoveValidator` and `checkMoveValidity`, keeping `INFO`/`DEBUG` logging at actual game transitions (`makeMove`, `undoMove`, terminal events).
- **Rationale**: Cuts candidate checks per ply from `~1,024` (16 pieces $\times$ 64 squares) down to `~40–90` pseudo-legal targets and stops multi-megabyte `app.log` writes during automated playouts.

### 6. FEN serialization, canonical repetition keys, and automatic draw alignment
- **Choice**:
  - Track `halfmoveClock: int = 0`, `fullmoveNumber: int = 1`, `draw: bool = False`, `drawReason: Optional[str] = None`, and `positionCounts: dict[ tuple, int ]` (with undo stack history stored on each `Move`).
  - **FEN Field 4 vs. Repetition Key**: `to_fen()` records `enPassantPossible` in algebraic notation whenever a 2-square pawn push just occurred (matching standard six-field FEN and `chess.Board.fen(en_passant="legacy")`), whereas the canonical repetition key includes `enPassantPossible` **only when at least one active-side pawn can legally execute the en-passant capture** (matching FIDE Article 9.2 and `python-chess` `board._transposition_key()`).
  - **Automatic draw triggers**: `update_game_state()` sets `draw = True` on stalemate (preserving `stalemate = True` as well for UI clarity), `halfmoveClock >= 100` (`"fifty-move-rule"`), `positionCounts[key] >= 3` (`"threefold-repetition"`), or FIDE dead-position material (`"insufficient-material"`: `K v K`, `K+N v K`, `K+B v K`, `K+B(...) v K+B(...)` where all bishops share the same square color `(r + c) % 2`). Parity tests compare against `chess.Board.is_game_over(claim_draw=True)`.
- **Rationale**: Distinguishing raw FEN en-passant target squares from *legal* en-passant availability in repetition keys avoids rare false negatives in threefold-repetition parity against `python-chess`, and automatic 50-move / 3-fold draws prevent infinite loops in future AI games without requiring a "Claim Draw" UI button.

## Risks / Trade-offs

- **[FEN `en_passant` convention mismatch in tests]** → `python-chess` `Board.fen()` defaults to `en_passant="legal"` (omitting field 4 unless pseudo-legally/legally capturable), whereas many external FEN suites write the target square unconditionally (`en_passant="legacy"`). Mitigation: `GameState.from_fen()` accepts any valid EP square, and parity tests compare `gs.to_fen()` against `board.fen(en_passant="legacy")` (or compare parsed board state + legal move sets directly).
- **[Breaking `CastlingRights` attributes]** → Any external script referencing `white_can_castle`/`black_can_castle` would break. Mitigation: `grep` across the repo confirmed references exist only in `src/game_engine.py` and `src/move_validation.py`.
- **[Moves accepted after draw/checkmate in Pygame UI]** → Currently `main.py` still processes clicks after checkmate/stalemate. Mitigation: Guard move execution in `main.py` (or `makeMove`) when `gs.checkmate or gs.stalemate or gs.draw`, while keeping `'z'` (`undoMove`) active so players can undo out of terminal positions.

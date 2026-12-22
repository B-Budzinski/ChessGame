# Design

## Context

See `proposal.md` for motivation. Currently `main.py` jumps directly into a synchronous `while running:` Pygame loop at `512 x 512` (`MAX_FPS = 15`) with a single `GameState` instance and no scene state machine. Integrating the trained `1000–1500` Elo checkpoint requires adding menu setup, perspective flipping for Black, and background AI execution without mutating `GameState` concurrently across threads.

## Goals / Non-Goals

**Goals:**
- Keep `GameState` strictly single-threaded on the main Pygame loop thread while running neural inference asynchronously on an isolated FEN snapshot in a worker thread.
- Keep the existing `512 x 512` window footprint clean and self-contained (zero external GUI widget frameworks beyond Pygame primitives).
- Cache the loaded `TorchPolicyValuePredictor` across games so starting a rematch via `Escape -> Start Game` is instantaneous.

**Non-Goals:**
- Networked multiplayer, chess clocks, or move-list sidebars requiring window resizing.
- Multi-persona difficulty dropdowns in v1 (CLI `--checkpoint` and `--temperature` flags allow swapping checkpoints without cluttering the v1 menu).

## Decisions

### 1. Explicit two-scene UI state machine (`MENU` vs `PLAYING`)
- **Choice**: Introduce an `AppScreen` enum (`MENU`, `PLAYING`) and a lightweight `MenuState` (`mode: GameMode` in `{HUMAN_VS_AI, HUMAN_VS_HUMAN}`, `side_choice: SideChoice` in `{WHITE, BLACK, RANDOM}`, `error_message: Optional[str]`) rendered by `UIRenderer.draw_start_menu(menu_state)` using clean Pygame button rects (supports both mouse clicks and keyboard navigation/Enter). Pressing `Escape` during `PLAYING` increments the AI session generation, clears selection state, and switches back to `MENU`.
- **Rationale**: Avoids nested modal event loops (unlike `show_promotion_dialog`'s blocking loop) so quit events and frame ticks are handled uniformly in `main.py`.

### 2. Bidirectional 180-degree coordinate transform for Black human perspective
- **Choice**: Add pure helper functions `logical_to_screen(row, col, flip_board)` and `screen_to_logical(s_row, s_col, flip_board)` (`(7 - r, 7 - c)` when `flip_board=True`, `(r, c)` otherwise). Set `flip_board = (mode == HUMAN_VS_AI and human_color == Player.BLACK)`. Notice `(r + c) % 2 == ((7 - r) + (7 - c)) % 2`, so checkerboard light/dark square parity (`a8` and `h1` both light in bottom-right) is naturally invariant under 180-degree rotation!
- **Rationale**: Centralizing the coordinate transform in two 2-line helpers guarantees mouse hit-testing, piece blitting, selected-square borders, and last-move highlights can never drift out of sync, while deliberately keeping this visual 180-degree flip separate from the neural encoder's rank-only (`7 - r, c`) canonicalization.

### 3. Thread-safe snapshot inference with generation-stamped cancellation
- **Choice**: Implement `AIGameController` (`src/ai/game_controller.py`) wrapping a single-thread `concurrent.futures.ThreadPoolExecutor(max_workers=1)` and a monotonic integer `generation`:
  - When `PLAYING` is non-terminal, `is_ai_turn` is `True`, and no future is currently active for `generation`:
    1. Serialize `fen_snapshot = gs.to_fen()` on the main thread and record `dispatched_at = time.monotonic()` and `dispatched_gen = self.generation`.
    2. Submit `_compute_uci_from_fen(adapter, fen_snapshot)` to the worker thread, which reconstructs a private `worker_gs = GameState.from_fen(fen_snapshot)`, calls `adapter.select_move(worker_gs)`, and returns `decision.uci`.
  - On each main-loop tick, poll `future.done()`. Only when `future.done()` **and** `time.monotonic() - dispatched_at >= min_move_delay_sec` (default `0.30s` for natural human pacing; configurable to `0.0s` in tests):
    - If `dispatched_gen == self.generation`, resolve the returned UCI string against `gs.get_all_possible_moves()` on the main thread and call `gs.makeMove(matched_move)`.
    - If `dispatched_gen != self.generation` (because the player pressed `'z'` undo or `Escape` while the worker was running), silently discard the stale result.
- **Rationale**: Passing an immutable FEN string across the thread boundary eliminates all shared-memory data races on `GameState.board` and `moveLog`, and the `generation` counter makes undo/menu cancellation lock-free and race-proof.
- **Alternatives considered**: Running batch-1 CPU inference synchronously on the main Pygame thread (`~2 ms`). Even though `~2 ms` fits inside a frame, first-move PyTorch/MPS lazy kernel warm-up can spike to `150–400 ms`, and enforcing a `300 ms` natural pacing delay synchronously with `pygame.time.wait()` would freeze window dragging and `z`/`Escape` responsiveness.

### 4. Turn-aware undo (`z`) in `Human vs AI` mode
- **Choice**:
  - In `Human vs Human`, `'z'` increments `generation` and calls `gs.undoMove()` once (existing behavior).
  - In `Human vs AI`:
    - Always increment `generation` first (cancelling any pending AI worker future) and clear `sqSelected`/`playerClicks`.
    - If it is currently the **AI's turn** (human just moved and AI hasn't replied yet, or game ended on human's checkmating/drawing move): undo `1` ply (`gs.undoMove()`) if `len(gs.moveLog) >= 1`, returning control to the human.
    - If it is currently the **human's turn** (AI already replied, or game ended on AI's checkmating/drawing move): undo `2` plies if `len(gs.moveLog) >= 2` (rolling back both AI reply and human move); if `len(gs.moveLog) == 1` (human is Black and AI just played move 1 as White), do **not** undo White's opening move (since undoing move 1 would immediately re-trigger White AI to move again).
- **Rationale**: Prevents the classic chess-GUI bug where pressing undo on your turn only undoes the AI's reply and immediately triggers the AI to move again, trapping the player.

## Risks / Trade-offs

- **[Worker thread lingering on window close]** → If `pygame.quit()` runs while an inference task is mid-flight, the Python process could wait briefly on executor shutdown. Mitigation: Call `controller.shutdown(wait=False, cancel_futures=True)` in `main()`'s `finally` block; a single batch-1 forward pass finishes in `< 10 ms` anyway.
- **[`15 FPS` menu feel]** → `GameConstants.MAX_FPS = '15'` is slightly sluggish for button hover/click responsiveness. Mitigation: Bump `MAX_FPS` to `'30'` (still negligible CPU for a 2D `512 x 512` surface).

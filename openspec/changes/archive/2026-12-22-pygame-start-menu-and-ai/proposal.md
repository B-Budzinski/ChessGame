# Proposal

## Why

Once we have a trained and evaluated `1000–1500` Elo checkpoint, players need an intuitive in-window way to choose between Human-vs-Human and Human-vs-AI play, pick their color, and play smoothly against the model without UI freezes, upside-down Black perspective, or broken undo loops.

## What Changes

- **In-window Pygame Start Menu & perspective handling**: Add an interactive start-menu screen (`Human vs AI` / `Human vs Human`, `White` / `Black` / `Random` side selection, `Start Game` action, and `Escape` return-to-menu shortcut), automatically flip board rendering and mouse-click square mapping when the human plays Black against the AI, and surface a non-crashing status notice if no model checkpoint is found on disk.
- **Non-blocking asynchronous AI opponent controller**: Add a single-worker background turn executor (`src/ai/game_controller.py`) that runs `ChessAIAdapter.select_move()` off the Pygame event thread (with a short natural response pacing floor and last-move square highlighting), blocks human board clicks during AI turns, and makes `'z'` undo in `Human vs AI` mode cleanly cancel in-flight inference and roll back to the human's prior decision point.
- **Optional CLI overrides**: Support `--checkpoint <path>` and `--temperature <float>` flags in `main.py` (defaulting to `checkpoints/lichess-1000-1500/best.pt` and `temperature=0.5`) so different trained personas can be launched directly from the terminal.

## Capabilities

### New Capabilities
- `pygame-start-menu`: In-window mode and side configuration menu, return-to-menu navigation, missing-checkpoint guardrails, and player-perspective board orientation.
- `async-ai-gameplay`: Non-blocking background AI turn execution, stale-result cancellation, turn-aware two-ply human undo, and last-move visual feedback during live Pygame play.

### Modified Capabilities
<!-- None -->

## Impact

- **Prerequisites**: Builds on `engine-rule-and-parity-fixes` (`GameState`), `board-and-move-encoding` (`ChessAIAdapter`), and `data-pipeline-and-training` (`TorchPolicyValuePredictor`).
- **Affected & new modules**: `main.py`, `src/ui_renderer.py`, `src/constants.py`, and new `src/ai/game_controller.py` + `src/menu_state.py` (or menu controller).
- **Tests**: New headless Pygame (`SDL_VIDEODRIVER=dummy`) tests in `tests/test_start_menu.py` and `tests/test_async_ai_gameplay.py`.

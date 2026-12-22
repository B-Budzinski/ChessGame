# Tasks

## 1. Start Menu State Machine & Perspective Coordinate Helpers

- [x] 1.1 Implement `AppScreen`, `GameMode`, `SideChoice`, `MenuState`, and bidirectional `logical_to_screen` / `screen_to_logical` 180-degree coordinate helpers in `src/menu_state.py` (with `MAX_FPS = '30'` in `src/constants.py`), plus `UIRenderer.draw_start_menu` and missing-checkpoint banner rendering in `src/ui_renderer.py`, verifying menu transitions, random color assignment, missing-checkpoint guardrails, and Black-perspective coordinate mapping under `SDL_VIDEODRIVER=dummy` via `pytest tests/test_start_menu.py`

## 2. Asynchronous AI Turn Controller & Turn-Aware Undo

- [x] 2.1 Implement `AIGameController` in `src/ai/game_controller.py` (single-worker `ThreadPoolExecutor` over FEN snapshots, monotonic `generation` cancellation, configurable `min_move_delay_sec`, cached `TorchPolicyValuePredictor` loading, and turn-aware 1-ply / 2-ply `Human vs AI` undo logic), verifying White/Black AI opening/reply moves, stale-future discarding on undo/reset, and 2-ply undo behavior via `pytest tests/test_async_ai_gameplay.py`

## 3. Main Loop Integration, Visual Cues & Documentation

- [x] 3.1 Wire `MenuState`, `AIGameController`, `--checkpoint` / `--temperature` CLI arguments, `Escape` return-to-menu handling, AI-turn click blocking, last-move origin/destination square highlighting, and `"AI thinking..."` status indicator into `main.py` and `src/ui_renderer.py`, update `README.md` with AI gameplay controls and CLI flags, and verify full headless `MENU -> PLAYING -> AI move -> Undo -> Escape -> Quit` lifecycle via `pytest tests/test_async_ai_gameplay.py`

# Proposal

## Why

With search and a second model, the game can offer opponents from casual to about 2000, but choosing between them would mean remembering command-line flags. Players should be able to pick a level in the menu.

## What Changes

- Add a level choice to the start menu for `Human vs AI`: `Casual`, `Club` and `Expert`.
- `Casual` is today's 1000-1500 model without search, and stays the default. `Club` is the 1900-2400 model without search. `Expert` adds search and is tuned to play at about 2000.
- If a level's model file is missing, the menu says which file it needs, and the other levels still work.
- `--checkpoint` and `--simulations` still override the level's settings, for experiments.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `pygame-start-menu`: level selection, and a missing-checkpoint notice for the chosen level.

## Impact

- `src/menu_state.py`, `src/ui_renderer.py`, `src/ai/game_controller.py`, `main.py`, `README.md` and the menu and gameplay tests.
- Builds on `add-policy-value-search` and uses the checkpoint from `train-club-model`. It can be built with fixture checkpoints before training finishes; only the final tuning needs the real one.

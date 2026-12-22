# Proposal

## Why

With search, the current model can offer opponents from casual to about 1880 on Stockfish's scale, but choosing between them would mean remembering command-line flags. Players should be able to pick a level in the menu.

## What Changes

- Add a level choice to the start menu for `Human vs AI`: `Casual`, `Club` and `Expert`.
- All three use today's 1000-1500 model with different amounts of search. `Casual` has none and stays the default, `Club` searches a little, and `Expert` searches the most.
- If a level's model file is missing, the menu says which file it needs. Each level names its own file, so `train-club-model` can later give levels different models.
- `--checkpoint` and `--simulations` still override the level's settings, for experiments.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `pygame-start-menu`: level selection, and a missing-checkpoint notice for the chosen level.

## Impact

- `src/menu_state.py`, `src/ui_renderer.py`, `src/ai/game_controller.py`, `main.py`, `README.md` and the menu and gameplay tests.
- Builds on `add-policy-value-search`. It does not need `train-club-model`, which comes later.

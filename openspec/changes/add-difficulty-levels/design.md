# Design

## Context

`AIGameController` holds one checkpoint path and caches one adapter. `MenuState` lays out rows of buttons from a dictionary, with a side row that appears only against the AI. The window stays 512 x 512.

## Goals / Non-Goals

**Goals:** three clearly different opponents, with no command-line knowledge needed.

**Non-Goals:** custom levels, a rating slider, adapting to the player, or showing a rating in the menu. Our Elo figures are on Stockfish's scale and would mislead players used to Lichess ratings.

## Decisions

### 1. Levels are fixed definitions in code
- **Choice**: a small table maps each level to a checkpoint path, simulation budget and temperature.

| Level | Checkpoint | Simulations | Temperature |
| --- | --- | --- | --- |
| Casual | `checkpoints/lichess-1000-1500/best.pt` | 0 | 0.5 |
| Club | `checkpoints/lichess-1000-1500/best.pt` | 50 | 0.5 |
| Expert | `checkpoints/lichess-1000-1500/best.pt` | 200, then tuned | 0.5 |

- Expert's budget is tuned until it scores 45-55% against Stockfish at `UCI_Elo` 2000. With the finished search, 50 simulations measured about 1655 and 200 about 1880, so Expert probably needs more than 200.
- `train-club-model` later decides whether Club and Expert switch to its checkpoint.

### 2. Cache one predictor per checkpoint
- **Rationale**: the levels share a model today, and switching levels should not reload files. Later levels may use another file; each network takes under 20 MB.

### 3. Overrides
- `--checkpoint`, `--simulations` and `--temperature` default to "not set", and replace only their own value in the chosen level.

### 4. Menu layout
- Add a level row between side and start, and move the start button and notice down. Up/Down reach it and Left/Right change it, as with the other rows.

## Risks / Trade-offs

- [Another session has a `feat/keyboard-cursor` branch that may touch the same input code] → check it before starting, and rebase on whichever lands first.
- [The notice area may overlap the new row] → check rendered screenshots with the longest message.
- [All levels share the habits of 1000-1500 players, corrected by search] → `train-club-model` addresses this.

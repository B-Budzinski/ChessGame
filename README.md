# Chess Game

A feature-rich chess game implementation in Python using Pygame, offering a complete chess playing experience with a graphical user interface.

## Features

- Complete chess rules implementation
- Interactive graphical user interface
- Legal move validation
- Pawn promotion
- Move undoing (using 'z' key)
- Game state logging
- Piece highlighting and move visualization

## Requirements

- Python 3.12 - 3.13
- [uv](https://docs.astral.sh/uv/)
- Pygame 2.6.1

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd ChessGame
```

2. Install dependencies with `uv`:
```bash
uv sync
```

   To also install the offline training dependencies (`chess`, `zstandard`, `tqdm`):
```bash
uv sync --group train
```

## Running the Game

To start the game, run:
```bash
uv run python main.py
```

## How to Play

- Click on a piece to select it
- Click on a valid destination square to make a move
- Double-click a square to deselect the piece
- Press 'z' to undo the last move
- When a pawn reaches the opposite end of the board, a promotion dialog will appear

## Playing Against the AI

The game opens on a start menu where you choose `Human vs AI` or `Human vs Human` and, against the AI, your color and the AI's level. Against the AI, the board always faces you. In `Human vs Human` it turns after every move to face the player to move.

| Level | How it plays |
| --- | --- |
| `Casual` (default) | On intuition, without looking ahead, but never misses a checkmate in one move |
| `Club` | Looks ahead 50 positions before each move |
| `Expert` | Looks ahead 200 positions before each move |

[docs/models.md](docs/models.md) lists each level's settings, measured strength and time per move.

Playing against the AI needs a trained checkpoint; `Human vs Human` does not. All levels use the one written by the training commands below. These options replace one setting in every level, for experiments:

| Option | Default | Meaning |
| --- | --- | --- |
| `--checkpoint` | The level's own | Model to play against |
| `--temperature` | The level's own (0.5) | Move variety: 0 always plays the model's top move, higher values are less predictable |
| `--simulations` | The level's own | Positions the AI looks ahead before each move: 0 plays on intuition and only looks for a checkmate in one move, higher values are stronger but slower |

| Control | In the menu | In a game |
| --- | --- | --- |
| Mouse | Choose options, start | Select and move pieces |
| Arrow keys | Choose options | |
| Enter | Start the game | |
| `z` | | Take back your last move and the AI's reply |
| Escape | | Abandon the game and return to the menu |

If the chosen level's checkpoint is missing or unusable, the menu names the file and you can still choose another level or start a `Human vs Human` game. If the AI fails to move during a game, press `z` to take back your move and try again.

## Training the AI Model

The AI imitates 1000-1500 Elo players and is trained on [Lichess games](https://database.lichess.org/#standard_games). Training is offline; install its dependencies with `uv sync --group train`.

### 1. Prepare a dataset

```bash
uv run --group train python scripts/prepare_dataset.py \
  --input data/raw/lichess_db_standard_rated_2019-01.pgn.zst \
  --output-dir data/lichess-1000-1500 \
  --max-positions 5000000
```

`--input` takes a local path or an HTTP(S) URL to a `.pgn` or `.pgn.zst` file, and can be repeated. Archives are streamed, never decompressed to disk, and reading stops at the position cap.

| Option | Default | Meaning |
| --- | --- | --- |
| `--min-elo`, `--max-elo` | 1000, 1500 | Band that both players must be in |
| `--min-base-seconds` | 300 | Shortest base time control |
| `--min-remaining-clk` | 15 | Skip moves made with less time left (seconds) |
| `--skip-opening-plies` | 4 | Skip the first plies of each game |
| `--max-positions`, `--max-games` | unlimited | Stop once reached |
| `--max-positions-per-game` | unlimited | Sample at most this many positions per game |

Each game goes entirely to `train` (90%), `val` (5%) or `test` (5%). The output directory is overwritten. If a run is interrupted, the shards written so far remain usable and `manifest.json` records `"complete": false`.

An input that ends early also stops the run with an error, unless a cap was reached first. When the input is a local file, or the server sends no length, two cuts cannot be detected: any cut in a plain `.pgn`, and a cut exactly between two zstd frames in a `.pgn.zst`. For downloaded archives, compare the file with the [published SHA-256 checksum](https://database.lichess.org/standard/sha256sums.txt) first.

### 2. Train

```bash
uv run --group train python scripts/train.py \
  --dataset-dir data/lichess-1000-1500 \
  --output-dir checkpoints/lichess-1000-1500 \
  --epochs 5
```

The device is chosen automatically (`mps`, `cuda`, then `cpu`). On an M3 Pro the default model trains at about 4,700 positions per second, or roughly 16 minutes per epoch for the dataset above.

After every epoch, validation loss and top-1/top-3 move accuracy are logged and two checkpoints are written:

- `best.pt`: lowest validation policy loss; use this one to play
- `last.pt`: most recent epoch, with optimizer state

To continue an interrupted run, repeat the command with `--resume checkpoints/lichess-1000-1500/last.pt`. Run either script with `--help` for all options.

## Evaluating the AI Model

`scripts/evaluate_model.py` measures how human-like a checkpoint is on the held-out `test` split, how strong it is in a match, or both in one run. It needs the same `train` dependency group as training.

```bash
uv run --group train python scripts/evaluate_model.py \
  --checkpoint checkpoints/lichess-1000-1500/best.pt \
  --dataset-dir data/lichess-1000-1500 \
  --opponent greedy-material \
  --output-json reports/best.json \
  --output-pgn reports/best.pgn
```

- `--dataset-dir` reports top-1/3/5 human move matching, policy loss, and win/draw/loss accuracy and Brier score (0 is perfect, 2 is worst), overall and per game phase. Only legal moves are ranked. It scores 100,000 random positions; use `--max-samples 0` for the whole split.
- `--opponent` plays a match and reports the score and Elo difference with a 95% interval. Each of 25 openings is played with both colors, so 50 games (`--num-games`) use the book once.

| Opponent | Options |
| --- | --- |
| `random` | Plays any legal move |
| `greedy-material` | Always takes the most material |
| `checkpoint` | `--opponent-checkpoint other.pt`, `--opponent-temperature` |
| `uci` | `--uci-engine` (default: `stockfish` on `PATH`), `--uci-elo`, `--uci-move-time`, `--uci-nodes` |

Only `uci` needs an external engine. Stockfish accepts `--uci-elo` from 1320 to 3190; for a weaker opponent, use a small `--uci-nodes` value instead. When the opponent's rating is known, from `--uci-elo` or `--opponent-elo`, the model's own rating is reported too.

`--simulations N` makes the evaluated model look ahead `N` positions before each move, as in the game. It applies to matches and to move matching, where moves are then ranked by how often the search visited them, with moves it found to allow mate in one last; policy loss and win/draw/loss scores still describe the network alone. Searching is many times slower, so also use a smaller `--max-samples` (for example 2000), and `--workers` to play several match games at the same time:

```bash
uv run --group train python scripts/evaluate_model.py \
  --checkpoint checkpoints/lichess-1000-1500/best.pt \
  --simulations 200 --opponent uci --uci-elo 2000 --num-games 100 --workers 8
```

More workers than fast CPU cores make each move slower, and leave a time-limited UCI engine less to work with.

The same `--seed` replays the same games with any number of workers, except against a UCI engine. An interval end marked "or more" or "or less" is only the limit of what that number of games can show. Run with `--help` for all options.

## Running the Tests

```bash
SDL_VIDEODRIVER=dummy uv run --group train pytest
```

## Project Structure

```
ChessGame/
├── docs/            # AI levels and their measured strength
├── images/          # Chess piece images
├── scripts/         # Offline dataset and training CLIs
├── src/             # Source code
│   ├── ai/                 # Board/move encoding, model, dataset, and training
│   ├── constants.py         # Game constants and configurations
│   ├── game_engine.py      # Core game logic
│   ├── move_validation.py  # Move validation rules
│   ├── moves.py           # Move handling
│   ├── resource_manager.py # Resource loading and management
│   └── ui_renderer.py     # UI rendering and display
├── main.py          # Main game entry point
├── pyproject.toml   # Project metadata and dependencies
└── uv.lock          # Reproducible dependency lockfile
```

## Logging

The game includes comprehensive logging functionality that records:
- Game start and termination
- Moves played, and how the game ended
- Move attempts and validation
- Invalid moves and errors

Logs are written to both the console and `app.log` file.

## Contributing

Not accepting contributions as this is a personal project, but if you'd like to contribute please reach out.
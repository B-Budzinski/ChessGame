# AI Levels

The start menu's levels are defined in [`src/ai/levels.py`](../src/ai/levels.py). All of them use the same model, trained on games between 1000-1500 rated Lichess players, and differ in how many positions they look ahead. Every level, including Casual, plays a checkmate in one move whenever there is one.

| Level | Checkpoint | Simulations | Temperature |
| --- | --- | --- | --- |
| Casual | `checkpoints/lichess-1000-1500/best.pt` | 0 | 0.5 |
| Club | `checkpoints/lichess-1000-1500/best.pt` | 50 | 0.5 |
| Expert | `checkpoints/lichess-1000-1500/best.pt` | 200 | 0.5 |

## Strength and speed

| Level | Elo on Stockfish's scale (95% range) | Top-1 human match | Time per move, mean | Time per move, longest |
| --- | --- | --- | --- | --- |
| Casual | about 1330-1350 | 46.6% | 0.03 s | 0.06 s |
| Club | 1655 (1586-1723) | 47.4% | 0.17 s | 0.23 s |
| Expert | 1879 (1828-1930) | 45.9% | 0.65 s | 1.40 s |

- **Elo** comes from matches against Stockfish 19 with limited strength (`UCI_Elo`) and 0.05 s per move. It compares levels with each other; it is not a Lichess or FIDE rating.
- **Top-1 human match** is how often the level's first choice was the move a person played, on 2,000 held-out positions.
- **Time per move** was measured on an M3 Pro over 40 positions from the matches below, including replaying the game so far. It is the slowest of three runs, made while the Mac was also busy with other work; in the other two, Expert's longest move took 0.8 s. The game also waits at least 0.3 s before showing an AI move.

## Levels against each other

100 games per match, from 25 openings played with both colors:

| Match | Won, drawn, lost | Score (95% range) | Elo difference (95% range) |
| --- | --- | --- | --- |
| Club against Casual | 94, 2, 4 | 95.0% (89-98%) | +512 (+360 to +663) |
| Expert against Club | 81, 8, 11 | 85.0% (77-91%) | +301 (+207 to +396) |

These gaps are wider than the ones measured against Stockfish.

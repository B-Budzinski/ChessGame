# Design

## Context

Measured in the first 7.9 million games of the January 2019 Lichess archive (base time of at least 5 minutes, both players in the band):

| Rating band | Share of games |
| --- | --- |
| 1000-1500 (current model) | 16.4% |
| 1800-2200 | 3.7% |
| 1900-2300 | 1.7% |
| 2000-2400 | 0.6% |

A sample extraction with 1900-2400 accepted 3,000 of 185,710 games and kept 69 positions per game in 16 seconds. At the archive's roughly 34 million games, that gives about 550,000 games.

Training speed on `mps` at batch size 512:

| Network | Parameters | Positions per second |
| --- | --- | --- |
| 6 x 128 (current) | 2.2M | 4,800 |
| 10 x 128 | 3.4M | 3,000 |
| 10 x 192 | 7.4M | 1,550 |

## Goals / Non-Goals

**Goals:** a checkpoint whose move choices match 1900-2400 rated players better than the current model does, and that plays stronger both with and without search.

**Non-Goals:** training on engine evaluations or self-play, which would make play less human; changing the board encoding; replacing the current model.

## Decisions

### 1. Rating band 1900-2400, base time of at least 5 minutes
- **Rationale**: it centers near 2000 and has enough games. Requiring 2000+ leaves only a third as many. Blitz would add volume but also more time-pressure mistakes.

### 2. At most 40 positions per game, whole archive
- **Rationale**: positions from one game share a single result, so many of them teach the value head little and encourage memorising. A cap of 40 still yields about 20 million positions, 4 times the current dataset.

### 3. Network of 10 blocks x 128 channels, 4 epochs
- **Rationale**: about 18 million training positions take roughly 100 minutes per epoch, so 4 epochs fit in one night. A single position takes 2.7 ms on the CPU, which keeps 200 simulations under about a second.
- **Alternative**: 10 x 192 doubles training time and slows search by half. Try it only if this model misses its goals.

### 4. How the result is judged
- **Human-likeness**: top-1 accuracy on the new dataset's test split, compared with the current model on the same positions. The club model must be higher.
- **Strength**: matches against Stockfish with 0 and 200 simulations, plus a direct match between the two models at the same budget.
- `add-difficulty-levels` ships first with the current model at every level. If the club model wins the direct match with search, Club and Expert switch to it and Expert's budget is tuned again; Casual keeps the current model.

## Risks / Trade-offs

- [An interrupted night loses the current epoch] → `last.pt` is written every epoch and `--resume` continues from it. `caffeinate` keeps the Mac awake.
- [Agents building other changes compete for the GPU] → start training when no other heavy work is running.
- [Lichess ratings are not Stockfish ratings] → judge progress by comparing models under the same conditions.

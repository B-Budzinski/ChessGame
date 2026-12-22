# Design

## Context

See `proposal.md` for motivation. Measured on the M3 Pro, single CPU thread:

| Step | Time |
| --- | --- |
| Network, one position (6 blocks x 128 channels) | 1.6 ms |
| Network, one position (10 x 128, planned club model) | 2.7 ms |
| `GameState` legal moves | 0.45 ms |
| `GameState` make + undo | 0.19 ms |
| `python-chess` legal moves | 0.02 ms |

The prototype used `python-chess` boards, one network call per simulation, and the settings in decision 2.

| Model and budget | Opponent | Score (100 games) | Implied Elo |
| --- | --- | --- | --- |
| 50 simulations | Stockfish 1700 | 45.5% | 1669 (1605-1730) |
| 200 simulations | Stockfish 2000 | 47.5% | 1983 (1921-2044) |

These prototype figures are too optimistic; see "Measured strength" for the results of the finished code.

## Goals / Non-Goals

**Goals:** get as close to 2000 on Stockfish's scale as the current checkpoint allows at roughly one second per move or less, and keep the AI recognisably human.

**Non-Goals:** maximum strength, thinking on the opponent's time, reusing the tree between moves, opening books, endgame tablebases, or batched GPU search. Batching several positions on `mps` is the next speed-up if more strength is wanted later.

## Decisions

### 1. Search over `GameState`, not `python-chess`
- **Choice**: `src/ai/search.py` walks a private `GameState` with `makeMove`/`undoMove`.
- **Rationale**: it keeps the rule that the game runs without `python-chess`, and it reuses the tested rules, encoder and terminal detection. It adds roughly 1 ms per simulation, which is less than the network's own cost.
- **Alternative**: `python-chess` is about 20 times faster at move generation, but it would become a runtime dependency (with a GPL licence) for at most a 30-40% gain overall.

### 2. PUCT with the prototype's settings
- **Choice**: AlphaZero-style PUCT with `c_puct = 1.5`; unvisited moves are valued at the parent's average minus `0.2`; no root noise. The value is `P(win) - P(loss)` and full win/draw/loss vectors are backed up, swapping win and loss at each ply. Finished positions use the exact result.
- **Rationale**: these settings produced the measurements above. The policy steers the search towards moves people play, which is why it stays human-like.
- **Mate rule, added to the prototype**: when the search finds a mating reply, the move that allowed it counts as lost. It is not explored again and is never chosen at any temperature, unless every move loses. Then the choice is made as if the rule did not exist. If every visited move is lost, the unvisited move with the highest prior is played.
- **Rationale for the rule**: with the prototype's settings alone, a favourite that allows mate in one was often still the most visited move. In 20,000 random test positions, 149 had such a favourite and a legal move that avoids the mate:

| Variant | Still allows mate, 50 / 200 simulations | Top-1 human match on 2,000 positions, 50 / 200 |
| --- | --- | --- |
| Prototype's settings | 76 / 60 of 149 | 47.5% / 45.7% |
| Unvisited moves valued from the network's own estimate | 73 / 52 | 46.7% / 46.2% |
| Mate rule (chosen) | 16 / 6 | 47.4% / 45.9% |

- **Likely cause**: once the favourite is seen to lose, the average drops to about -1. Unvisited moves are valued 0.2 below that, so they are often never tried.
- **Limit**: some mates stay unfound within the budget, 6 of 149 at 200 simulations.

### 3. Final move
- **Choice**: sample from visit counts raised to `1 / temperature` with top-p, through the adapter's existing sampling code. The mate-in-one check from `add-mate-in-one-check` runs first and skips the search.

### 4. Repetition needs the game's history
- **Choice**: `AIGameController` passes the starting FEN and the list of UCI moves to the worker instead of only the current FEN, and the worker replays them. This still shares no mutable state between threads.
- **Rationale**: a FEN has no earlier positions, so a winning AI could walk into threefold repetition.
- `GameState.startFen` keeps the FEN that a game started from, so that the controller can send it.

### 5. Cancellation
- **Choice**: the search checks a `threading.Event` between simulations. `cancel()` sets the event of the current job; each job gets its own.

### 6. Parallel matches
- **Choice**: `--workers N` (default 1) uses spawned processes. Each game is seeded by its index and each worker owns its model and UCI engine, with one thread for torch.

### 7. Defaults
- `--simulations` defaults to `0` in the game and the evaluator, so nothing changes until a budget is chosen. `add-difficulty-levels` picks budgets for players.

### 8. Log only moves that are played
- **Choice**: `GameState` stops logging turn changes, new states and game endings. The game logs each played move and how the game ended instead, for both players.
- **Rationale**: the search makes and undoes thousands of moves per turn. Today every one would write to the console and `app.log`, including "Checkmate!" for games that never happened, and slow the search down. The mate-in-one check already causes a small version of this.
- **Alternative**: switching logging off during a search. Rejected because the search runs in a thread, and that would also hide the main thread's messages.

### 9. What evaluation with search reports
- Move matching ranks moves by visit count, with lost moves last, so the ranking agrees with what the search would choose. It does not use the mate-in-one shortcut from the game, because it measures the search itself.
- Policy loss and win/draw/loss scores still describe the network alone. A search has no probability for moves it never visited, and the network's scores stay comparable between reports.

## Measured strength

Final code, temperature 0.5, against Stockfish 19 with 0.05 s per move and 8 games at a time:

| Budget | Opponent | Games | Score (95% range) | Implied Elo (95% range) |
| --- | --- | --- | --- | --- |
| 200 simulations | `UCI_Elo` 2000 | 200 (+57 =19 -124) | 33.3% (27-40%) | 1879 (1828-1930) |
| 50 simulations | `UCI_Elo` 1700 | 100 (+40 =7 -53) | 43.5% (34-53%) | 1655 (1586-1723) |

The 200-simulation score is below the 40% that task 4.1 sets as the threshold for an investigation. It found:

- **No difference in the search.** Without the mate rule, it gave exactly the prototype's visit counts in all 640 match positions compared.
- **The mate rule rarely matters.** It changed the most visited move in 0.5% of those positions. Its effect on the score was not measured in a match.
- **The prototype scored too many draws.** It ended a game as soon as a player could claim a draw, even if nobody would. The arena plays on until the draw happens. Scored the prototype's way, the same 200 games give 41.3% instead of 33.3%, and 40 results change.
- **Still unexplained:** the remaining gap between 41.3% and the prototype's 47.5%. Chance over the prototype's 100 games is large enough to cause it, but this was not confirmed. A repeat of the prototype's match and a match without the mate rule were planned and not run.

The user accepted this strength on 2026-12-22.

Human move matching on the same 2,000 test positions:

| Simulations | Top-1 | Top-3 | Top-5 |
| --- | --- | --- | --- |
| 0 | 46.6% | 75.4% | 85.1% |
| 50 | 47.4% | 75.3% | 85.4% |
| 200 | 45.9% | 75.5% | 85.7% |

## Risks / Trade-offs

- [`GameState` search is slower than the prototype] → acceptance is at most 1.5 s per move at 200 simulations with the current checkpoint, measured outside the test suite. If it misses, profile before changing the approach. Measured: 0.58 s on average and 0.83 s at most over 30 test positions, and 0.14 s and 0.18 s at 50 simulations.
- [Stockfish's Elo limit is calibrated for slower games] → results are a consistent yardstick, not a human rating. Every report names the opponent, its Elo setting and its move time.
- [The value head learned from 1000-1500 games may misjudge some positions] → `train-club-model` provides a better one.
- [Search threads could slow the window] → torch and numpy release the GIL during network calls; verify the frame time stays below 50 ms during a search. Frame time means the work done in one frame, without the wait that caps the frame rate. Measured in the app loop with a dummy display, 30 AI moves per budget:

| Simulations | Run | Longest work in one frame | Longest gap between frame starts, with the 33 ms cap |
| --- | --- | --- | --- |
| 50 | before the mate rule | 31 ms | 40 ms |
| 50 | final code | 38 ms | 44 ms |
| 200 | before the mate rule | 24 ms | 55 ms |
| 200 | final code | 17 ms | 42 ms |

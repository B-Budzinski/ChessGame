# Design

## Context

See `proposal.md` for motivation. This change sits downstream of `data-pipeline-and-training` and upstream of `pygame-start-menu-and-ai`. It validates both statistical alignment with `1000–1500` human decisions on the held-out `test` split and practical full-game playability inside `GameState`.

## Goals / Non-Goals

**Goals:**
- Compute legal-move-masked `top-1`/`top-3`/`top-5` human move-matching accuracy and 3-way WDL calibration on `test` shards without modifying the 137-byte shard schema.
- Exercise the exact runtime `GameState` + `ChessAIAdapter` path during arena matches so offline evaluation doubles as a full-game legality stress test.
- Work out of the box with zero external binaries (built-in baselines + checkpoint-vs-checkpoint) while seamlessly supporting Stockfish (`UCI_LimitStrength` + `UCI_Elo`) when installed.

**Non-Goals:**
- Graphical board playback or live UI tournament viewer (exported PGNs can be opened in Lichess/GUI tools).
- Distributed multi-machine SPRT (`cutechess-cli` cluster scale); `50–200` local games on M3 Pro take under a couple of minutes.

## Decisions

### 1. Reconstruct canonical `chess.Board` from `(18, 8, 8)` tensors for exact legal-masked test metrics
- **Choice**: During held-out `test` shard evaluation (`src/ai/eval_metrics.py`), unpack batches to `(B, 18, 8, 8)` for GPU/MPS forward passes, and reconstruct a canonical White-to-move `chess.Board` from each sample's 18 planes on CPU to obtain its exact `(4672,)` legal move mask before computing masked log-softmax NLL and `top-1`/`top-3`/`top-5` move accuracy. Classify game phase directly from piece planes (`endgame`: total major/minor pieces $\le 6$; `opening`: total pieces $\ge 30$ with $\ge 4$ unmoved minor pieces on home rank; `middlegame`: all other positions).
- **Rationale**: Because the `(18, 8, 8)` representation is already canonically oriented to the active player and encodes all 12 piece bitmaps, all 4 castling rights, and any legal en-passant target square, it maps 1-to-1 to a canonical White-to-move board—avoiding `584` extra mask bytes per sample across multi-million-position training shards while still producing exact legal-masked metrics on the `5%` test split.
- **Alternatives considered**: Reporting unmasked `4,672`-way accuracy only. Rejected because unmasked accuracy slightly underestimates runtime accuracy and is less comparable to published Maia human-similarity numbers.

### 2. Drive arena matches through runtime `GameState` + `ChessAIAdapter`
- **Choice**: In `src/ai/arena.py`, maintain `GameState` as the authoritative match board (`gs.makeMove(...)` on every ply), wrapping the evaluated checkpoint in `ChessAIAdapter(TorchPolicyValuePredictor.from_checkpoint(...), ...)`. Keep a synchronized `chess.Board` alongside `GameState` solely for querying external `chess.engine.SimpleEngine` UCI opponents and serializing `chess.pgn.Game` move histories.
- **Rationale**: Ensures every move selected by the AI checkpoint is tested end-to-end against `GameState`'s move validator, promotion notation, and automatic draw rules before shipping to Pygame.
- **Device**: Matches always run on the CPU, where single-position inference is faster than on `mps` and repeatable; `--device` applies to test-split evaluation only.

### 3. Curated balanced opening book & paired color alternation
- **Choice**: Ship a built-in tuple of `25` standard balanced 4-ply human opening lines (UCI move lists covering `1. e4`, `1. d4`, `1. c4`, and `1. Nf3` complexes) in `src/ai/arena.py`. For `--num-games N`, iterate opening lines and play each line twice—once with the evaluated checkpoint as White and once as Black—up to FIDE termination or `--max-plies` (default `300`, adjudicated as draw).
- **Rationale**: At low sampling temperatures (`temperature <= 0.5`), starting every game from the initial position causes deterministic or near-deterministic opponents to repeat identical games, collapsing effective sample size and exaggerating Elo variance.

### 4. Built-in baselines, optional UCI Stockfish adapter, and regularized Elo CI
- **Choice**:
  - Define an `ArenaOpponent` protocol (`choose_uci_move(gs, board, rng) -> str`) with four implementations:
    1. `RandomOpponent`: uniform random legal move.
    2. `GreedyMaterialOpponent`: 1-ply static material + capture heuristic (`Q=9, R=5, B=3, N=3, P=1`) with random tie-breaking.
    3. `CheckpointOpponent`: second `ChessAIAdapter` loaded from another `.pt` checkpoint (or different temperature).
    4. `UCIEngineOpponent`: wraps `chess.engine.SimpleEngine.popen_uci(binary_path)` configured with `UCI_LimitStrength=True` and `UCI_Elo=<target_elo>` (note: Stockfish `UCI_Elo` minimum is typically `1320`, right inside our `1000–1500` target band!) and configurable move time (default `0.05s`/move).
  - Compute match score $\bar{s} = (W + 0.5 D) / N$ and its 95% Wilson score interval, which assumes the largest variance the score allows. Clamp the score and both interval ends to `[0.5 / (N + 1), (N + 0.5) / (N + 1)]` before $\Delta \text{Elo}(p) = -400 \log_{10}(1/p - 1)$ so `100%` or `0%` sweeps (e.g., against `RandomOpponent`) produce finite bounds, and flag clamped ends (`elo_ci_95_capped`) because the true value may lie beyond them.
- **Rationale**: A sample standard error is undefined for one game, zero when every game has the same result, and too small near a sweep, where it gave `49-1-0` a higher lower bound than `50-0-0`. Wilson is defined for every tally, and a better score never lowers a bound. The cost is a somewhat wider interval when many games are drawn.

## Risks / Trade-offs

- **[Stockfish minimum `UCI_Elo` floor (~1320)]** → Modern Stockfish clamps `UCI_Elo` to `[1320, 3190]`, so it cannot directly simulate a `1000` Elo anchor via `UCI_Elo` alone. Mitigation: `1320–1500` sits squarely inside our `1000–1500` target band (e.g., a `-70` Elo delta vs. Stockfish `1320` anchors ~`1250` Elo!), and `UCIEngineOpponent` also exposes `--uci-nodes` (e.g., `nodes=1`..`50`) for sub-1320 calibration.
- **[CPU cost of `chess.Board` reconstruction on huge test splits]** → Reconstructing `chess.Board` in Python takes `~40 µs`/position (`~4s` for `100,000` test positions). Mitigation: Cap default test-split evaluation at `--max-samples 100000`, drawn as a seeded random subset because shards are in archive order (more than enough for `< 0.3%` accuracy standard error) with `--max-samples 0` for full-split runs.

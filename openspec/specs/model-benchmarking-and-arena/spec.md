# model-benchmarking-and-arena Specification

## Purpose
Evaluates trained chess model checkpoints offline against held-out human move datasets and live match opponents to quantify human move similarity, outcome calibration, runtime legality, and estimated playing Elo.

## Requirements

### Requirement: Phase-segmented held-out human move and outcome metrics
Given a trained checkpoint and a held-out test split, the evaluator SHALL compute legal-move-masked `top-1`, `top-3`, and `top-5` human move-matching accuracy, masked policy negative log-likelihood, and 3-way `Loss/Draw/Win` accuracy and Brier calibration score both overall and segmented by game phase (`opening`, `middlegame`, `endgame`).

#### Scenario: Held-out benchmark reports overall and per-phase metrics
- **WHEN** offline dataset evaluation runs on a held-out test shard containing opening, middlegame, and endgame positions
- **THEN** the evaluator outputs finite overall and per-phase masked `top-1`/`top-3`/`top-5` accuracies, policy negative log-likelihood, and WDL Brier score in `[0.0, 2.0]`

### Requirement: Color-balanced arena match execution
The arena runner SHALL play paired White/Black games from a configurable set of balanced starting positions through the runtime game engine, supporting built-in baseline opponents (`random`, `greedy-material`), checkpoint-vs-checkpoint matches, and optional strength-limited external UCI chess engines, while verifying that zero illegal moves occur across all plies.

#### Scenario: Paired opening games alternate colors fairly
- **WHEN** an arena match of `2 * K` games runs against a baseline or UCI opponent using `K` opening positions
- **THEN** each opening position is played twice with colors swapped between the evaluated model and the opponent, and every completed game terminates via a valid FIDE terminal condition or configured ply cap

#### Scenario: Missing external UCI binary degrades gracefully
- **WHEN** a user invokes built-in baseline evaluation without an external UCI engine installed, or specifies an unavailable UCI binary path
- **THEN** built-in baseline matches execute normally without requiring an external binary, and an explicit unavailable-engine error is reported only when UCI evaluation was explicitly requested

### Requirement: Elo difference estimation and structured game export
From completed arena match results (`Wins`, `Draws`, `Losses`), the evaluator SHALL compute the score percentage, maximum-likelihood logistic Elo difference with 95% confidence bounds (anchored to the opponent's known rating when provided), write a machine-readable JSON summary report, and export played games in standard PGN format when requested.

#### Scenario: Match summary emits Elo interval and PGN archive
- **WHEN** an arena match completes with `--output-json` and `--output-pgn` paths configured
- **THEN** the JSON report records `wins`, `draws`, `losses`, `score_pct`, `elo_diff`, and `elo_ci_95`, and the PGN file contains one valid parseable PGN game record per played match game

### Requirement: Evaluation with search
The evaluator SHALL accept a simulation budget that applies to the evaluated model in both arena matches and held-out human move matching, and SHALL record it in the JSON report. For move matching with search, moves SHALL be ranked by visit count, with ties broken by policy probability and moves found to allow an immediate checkmate last.

#### Scenario: Searching model is evaluated
- **WHEN** an evaluation runs with a budget of `50` on a test split and against a baseline opponent
- **THEN** the report contains match results and `top-1`/`top-3`/`top-5` accuracy for the searching model, along with the budget used

### Requirement: Parallel match games
The evaluator SHALL be able to play match games across a configurable number of worker processes. For the built-in opponents, the same seed SHALL give the same games in the same order for any number of workers.

#### Scenario: Worker count does not change results
- **WHEN** the same seeded match against `greedy-material` runs with `1` worker and with `4` workers
- **THEN** the games, their order, and the reported statistics are identical

#### Scenario: A worker fails
- **WHEN** one worker hits an error during a match
- **THEN** the match stops with a clear error, finished games are kept in the report, and no worker or chess engine process is left running

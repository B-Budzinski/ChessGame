# Spec Delta

## ADDED Requirements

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

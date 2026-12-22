# move-action-codec Specification

## Purpose
Provides a reversible spatial `(73, 8, 8)` (`4,672`-action) canonical move index mapping, legal-move boolean mask generation, and masked temperature-controlled policy move selection shared across offline training and live gameplay.

## Requirements

### Requirement: Bijective spatial move action indexing
For any valid board position, the move codec SHALL map every legal chess move in canonical side-to-move coordinates (sharing 1-step queen-ray planes for queen promotions while reserving 9 dedicated planes for knight, bishop, and rook underpromotions) to a unique integer index in `[0, 4672)` on a `(73, 8, 8)` spatial grid, and SHALL decode any legal index back to the position's exact active-perspective UCI move string.

#### Scenario: Black moves mirror ranks before and after indexing
- **WHEN** Black plays `e7e5` or `a2a1n` on Black's turn
- **THEN** `e7e5` encodes to the exact same action index as White playing `e2e4`, and decoding that index on Black's turn yields `e7e5` (and `a2a1n` round-trips identically to its underpromotion index and back)

#### Scenario: All four promotion piece types map to distinct indices
- **WHEN** a pawn promotes from `e7` to `e8` (or `e2` to `e1` for Black)
- **THEN** `q`, `r`, `b`, and `n` promotions map to four distinct action indices in `[0, 4672)` and each decodes back to its exact 5-character UCI string

### Requirement: Cross-engine legal-move mask equivalence
The move codec SHALL construct a `(4672,)` boolean legal-move mask for any position such that the set of true indices produced from the runtime game state equals the set of true indices produced from the offline reference board.

#### Scenario: Runtime and offline legal masks match one-to-one
- **WHEN** legal-move masks are built for White-to-move and Black-to-move positions containing castling, en-passant captures, and promotions
- **THEN** both masks have `True` at the exact same indices and the true count equals the number of legal moves in the position

### Requirement: Masked policy move selection
Given raw policy logits of length `4,672`, a 3-way win/draw/loss value vector, and a non-terminal position, the inference adapter SHALL mask all illegal action indices to negative infinity before normalization. It SHALL return a checkmating move whenever one is legal, and otherwise a strictly legal move according to configured greedy (`temperature == 0`) or temperature/top-p stochastic sampling.

#### Scenario: High logits on illegal actions are never selected
- **WHEN** a predictor outputs larger logits for illegal move indices than for any legal move index
- **THEN** the adapter assigns zero probability to all illegal indices and returns a legal move from the active position

#### Scenario: Zero temperature selects highest-logit legal move deterministically
- **WHEN** move selection runs with `temperature = 0.0` and search disabled (a budget of `0` simulations) on a position with distinct legal move logits and no mate in one
- **THEN** the adapter deterministically returns the legal move corresponding to the maximum legal logit alongside normalized win/draw/loss probabilities

#### Scenario: Mate in one is always played
- **WHEN** at least one legal move gives checkmate and the policy strongly prefers another move
- **THEN** the adapter returns a checkmating move at every temperature

#### Scenario: Several mates are available
- **WHEN** more than one legal move gives checkmate
- **THEN** the adapter returns the checkmating move with the highest policy logit

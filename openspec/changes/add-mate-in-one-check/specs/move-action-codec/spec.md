# Spec Delta

## MODIFIED Requirements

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

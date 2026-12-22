# policy-value-search Specification

## Purpose
Chooses AI moves by looking ahead from the current position with the network's move probabilities and win/draw/loss estimate, so that playing strength can be raised without retraining while play stays human-like.

## Requirements

### Requirement: Budgeted lookahead move selection
Given a non-terminal position and a budget of `N > 0` simulations, the search SHALL evaluate at most `N + 1` positions with the network, SHALL return a legal move, and SHALL leave the caller's game state unchanged. With a budget of `0`, move selection SHALL behave exactly as it does without search.

#### Scenario: Search respects its budget and the game state
- **WHEN** a search with a budget of `50` runs on a middlegame position
- **THEN** the network evaluates at most `51` positions, the returned move is legal, and the position, clocks and move history are the same as before

#### Scenario: Zero budget matches policy-only play
- **WHEN** moves are selected with a budget of `0` and a fixed random seed
- **THEN** they are identical to the moves selected without search

### Requirement: Search corrects the policy using outcomes
The search SHALL score finished positions by the rules of chess instead of the network, and SHALL shift its choice towards moves with better resulting outcomes even when the policy prefers another move.

#### Scenario: A losing favourite is abandoned
- **WHEN** the policy's favourite move allows an immediate checkmate, another legal move does not, and the search has found that mate
- **THEN** the search does not choose the losing move at any temperature

#### Scenario: Every move allows mate
- **WHEN** the search has found an immediate checkmate after every legal move
- **THEN** it still returns a legal move, chosen from the visit counts as usual

#### Scenario: A repetition is recognised as a draw
- **WHEN** the side to move is winning and one legal move would complete a threefold repetition of positions from the actual game
- **THEN** the search scores that move as a draw

### Requirement: Human-like choice among searched moves
The search SHALL choose its move from the root visit counts using the configured temperature and top-p, leaving out moves it has found to allow an immediate checkmate unless every move does. It SHALL return the most visited of the remaining moves at temperature `0`, and SHALL report win/draw/loss probabilities averaged over the search from the active player's perspective.

#### Scenario: Temperature controls variety
- **WHEN** the same position is searched repeatedly with different random seeds
- **THEN** temperature `0` always returns the most visited move that does not lose to a found mate, while temperature `0.5` can return other well-visited moves, and reported probabilities sum to `1.0`

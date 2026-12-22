# Spec Delta

## ADDED Requirements

### Requirement: Prompt cancellation of a running search
When undo, Escape or closing the window makes a running AI search obsolete, the game controller SHALL stop that search early, so that the next AI move does not wait for the remaining simulations.

#### Scenario: Undo during a long search
- **WHEN** the player presses `z` while the AI is searching with a large budget and then makes another move
- **THEN** the old search stops before using its remaining budget, its result is discarded, and the AI starts on the new position

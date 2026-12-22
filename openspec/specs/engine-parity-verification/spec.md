# engine-parity-verification Specification

## Purpose
Guarantees behavioral equivalence between the game's custom chess engine and a reference FIDE chess engine across tactical benchmark positions and randomized multi-game trajectories so offline training and runtime play share identical legal move masks and game outcomes.

## Requirements

### Requirement: Tactical benchmark legal-move parity
The verification suite SHALL assert that for a curated set of tactical and edge-case FEN positions—covering castling restrictions, en-passant pins, promotions, double checks, and near-draw states—the set of legal UCI moves emitted by the custom engine matches the reference chess implementation one-to-one.

#### Scenario: Tactical FEN benchmark comparison
- **WHEN** the verification suite evaluates each curated benchmark FEN position
- **THEN** the custom engine produces the exact same set of legal UCI move strings and check/terminal status flags as the reference engine

### Requirement: Randomized game-trajectory and undo parity
The verification suite SHALL simulate seeded multi-game trajectories by sampling moves uniformly at random and asserting at every ply that legal UCI move sets, post-move FEN fields, terminal game outcomes, and move-undo state rollbacks match the reference chess implementation.

#### Scenario: Seeded random playout parity across full games
- **WHEN** the verification suite executes at least 100 seeded random games up to termination or a bounded ply cap
- **THEN** at every ply the custom engine's legal UCI move set and terminal state (`checkmate`, `stalemate`, or `draw`) match the reference engine with zero mismatches

#### Scenario: Multi-step undo invariance during playouts
- **WHEN** a sequence of legal moves is executed and undone in reverse order during verification
- **THEN** the exported FEN and legal UCI move set after undoing match the exact pre-move snapshot at every step

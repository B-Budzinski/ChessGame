# chess-rules-engine Specification

## Purpose
Defines the FIDE chess rules, move legality, UCI move notation, FEN serialization, terminal draw/win conditions, and undo state-restoration guarantees of the core chess engine.

## Requirements

### Requirement: Independent castling rights tracking
The engine SHALL track kingside and queenside castling rights independently for both White and Black, revoking only the affected side's right when a rook moves or is captured on its starting square, and revoking both rights for a player when that player's king moves.

#### Scenario: Moving one rook preserves opposite-wing castling
- **WHEN** White moves the h1 rook while the e1 king and a1 rook remain unmoved
- **THEN** White kingside castling is revoked while White queenside castling remains legal

#### Scenario: Capturing an unmoved rook revokes that wing's castling right
- **WHEN** an opponent piece captures an unmoved rook on a8
- **THEN** Black queenside castling is revoked while Black kingside castling remains unaffected

### Requirement: Castling path clearance and king-safety checks
The engine SHALL permit castling only when all squares between the king and the castling rook are empty, the king is not currently in check, and neither the transit square nor the destination square of the king is attacked by an opponent piece.

#### Scenario: Queenside castling blocked by b-file piece
- **WHEN** White attempts queenside castling while b1 is occupied and c1 and d1 are empty
- **THEN** the engine rejects the castling move as illegal

#### Scenario: Castling out of or through check is rejected
- **WHEN** the active player's king is in check or the king's transit square (d1/f1 or d8/f8) is attacked by an opponent piece
- **THEN** the engine rejects castling on that wing as illegal

### Requirement: Accurate square attack and pin simulation
The engine SHALL evaluate square attacks strictly according to piece capture geometry—excluding non-capturing pawn pushes and two-square king castling displacements—and MUST simulate full board mutations (including removing an en-passant captured pawn) when testing whether a move leaves the active player's king in check.

#### Scenario: Pawn forward square is not treated as attacked
- **WHEN** an opponent king attempts to move onto an empty square directly in front of a pawn with no other attackers
- **THEN** the engine treats that square as unattacked and allows the king move

#### Scenario: En passant exposing a horizontal rook pin is illegal
- **WHEN** an en-passant capture removes both pawns from a rank and exposes the active player's king to a horizontal rook or queen attack
- **THEN** the engine rejects the en-passant capture as illegal

#### Scenario: En passant capturing a checking pawn is legal
- **WHEN** an opponent pawn double-advances to deliver check and can be captured en passant without exposing another check
- **THEN** the engine includes the en-passant capture among legal moves

### Requirement: Complete pawn promotion enumeration and UCI notation
When enumerating all legal moves for a position, the engine SHALL emit four distinct legal moves (`Queen`, `Rook`, `Bishop`, `Knight`) for each legal pawn promotion target, and SHALL format move notation in standard UCI format (`<from><to>` for non-promotions and `<from><to><q|r|b|n>` for promotions).

#### Scenario: Enumeration emits four promotion candidates per target square
- **WHEN** a pawn on e7 can legally advance to an empty e8 square without capture
- **THEN** legal move enumeration emits four moves annotated in UCI as `e7e8q`, `e7e8r`, `e7e8b`, and `e7e8n`

#### Scenario: Interactive promotion selection remains supported
- **WHEN** a human player selects a pawn promotion move via start and destination coordinates before choosing the promoted piece
- **THEN** the engine validates the move's legality and applies the chosen promotion piece upon execution

### Requirement: Standard FIDE draw detection
The engine SHALL detect and mark a game as drawn when no checkmate has occurred and any of the following conditions holds: stalemate, the halfmove clock reaches 100 plies without a pawn move or capture (50-move rule), the same canonical position occurs for the third time (threefold repetition), or neither side has sufficient mating material.

#### Scenario: Fifty-move rule terminates game as draw
- **WHEN** 100 consecutive plies occur without any pawn movement or piece capture
- **THEN** the engine marks the game state as a draw

#### Scenario: Threefold repetition terminates game as draw
- **WHEN** a move produces a board position with identical piece placement, active player, castling rights, and legal en-passant availability for the third time in the game
- **THEN** the engine marks the game state as a draw

#### Scenario: Insufficient material terminates game as draw
- **WHEN** a move reduces remaining pieces to a dead position (K vs K, K+N vs K, K+B vs K, or K+B vs K+B with bishops on the same square color)
- **THEN** the engine marks the game state as a draw

### Requirement: Deterministic undo restoration
Undoing a move SHALL restore the exact prior board placement, active turn, castling rights, en-passant availability, halfmove/fullmove clocks, repetition history, and terminal/check status flags (`in check`, `checkmate`, `stalemate`, `draw`).

#### Scenario: Undoing a checkmating or drawing move clears terminal status
- **WHEN** a move results in checkmate, stalemate, or draw and is subsequently undone
- **THEN** all terminal status flags revert to false and the prior legal move set is restored

### Requirement: FEN import and export
The engine SHALL support loading any valid six-field FEN string into a playable game state and exporting the current game state as a standard six-field FEN string.

#### Scenario: FEN round-trip preserves position state
- **WHEN** a valid six-field FEN position is loaded into the engine and immediately exported back to FEN
- **THEN** the exported piece placement, active color, castling availability, en-passant square, halfmove clock, and fullmove number match the input FEN

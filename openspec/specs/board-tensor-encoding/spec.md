# board-tensor-encoding Specification

## Purpose
Defines a canonical, side-to-move-oriented spatial board tensor representation and compact shard serialization format that produces identical neural network inputs across offline training boards and runtime gameplay states.

## Requirements

### Requirement: Side-to-move canonical orientation
The board encoder SHALL represent every chess position as an `(18, 8, 8)` floating-point tensor oriented from the active player's perspective, leaving files `a` through `h` mapped to columns `0` through `7` while vertically mirroring ranks when Black is to move so the active player's home rank is always row `7` and the opponent's home rank is always row `0`.

#### Scenario: Symmetric opening positions produce identical piece planes
- **WHEN** White is to move in the starting position versus Black is to move after `1. e2e4` mirrored against an unmoved White side
- **THEN** the active player's king resides at row `7`, column `4` and the active player's kingside rook resides at row `7`, column `7` in both encoded tensors

### Requirement: Eighteen-plane spatial feature layout
The `(18, 8, 8)` tensor SHALL encode active-player piece occupancy in planes `0..5` (`Pawn, Knight, Bishop, Rook, Queen, King`), opponent piece occupancy in planes `6..11` in the same order, constant-valued castling rights in planes `12..15` (`active kingside`, `active queenside`, `opponent kingside`, `opponent queenside`), legal en-passant target square occupancy in plane `16`, and the normalized halfmove clock `min(halfmove_clock, 100) / 100.0` in plane `17`.

#### Scenario: En-passant plane marks target only when legally capturable
- **WHEN** a pawn advances two squares to create an en-passant target square
- **THEN** plane `16` contains `1.0` at the canonical target coordinate if and only if the active player has at least one legal en-passant capture to that square, and `0.0` everywhere otherwise

#### Scenario: Castling planes swap sides on Black's turn
- **WHEN** White retains only kingside castling and Black retains only queenside castling on Black's turn to move
- **THEN** plane `13` (`active queenside`) and plane `14` (`opponent kingside`) are filled with `1.0` while planes `12` and `15` are filled with `0.0`

### Requirement: Lossless compact shard packing and unpacking
The board encoder SHALL provide compact binary packing and unpacking routines for batch dataset storage such that unpacking a packed position reproduces the original `(18, 8, 8)` tensor within exact floating-point representation of the `0..100` integer halfmove clock.

#### Scenario: Round-trip pack and unpack preserves tensor values
- **WHEN** a batch of canonical `(18, 8, 8)` board tensors with halfmove clocks in `[0, 150]` is packed to compact storage format and unpacked back to `float32`
- **THEN** every unpacked `(18, 8, 8)` tensor equals the original tensor with maximum absolute difference `<= 1e-6`

### Requirement: Cross-engine bit-for-bit tensor parity
Encoding the same valid chess position via the runtime game-state encoder and via the offline reference-board encoder SHALL produce bit-for-bit identical `(18, 8, 8)` `float32` tensors without importing the offline chess library during runtime gameplay.

#### Scenario: Runtime and offline encoders match across game trajectories
- **WHEN** positions from tactical benchmarks and multi-game random playouts (covering White/Black turns, castling rights transitions, legal and pinned pseudo-en-passant squares, promotions, and nonzero halfmove clocks) are encoded by both encoders
- **THEN** the resulting `(18, 8, 8)` `float32` arrays are bit-for-bit equal at every ply

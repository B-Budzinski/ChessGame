# Proposal

## Why

Our offline supervised training pipeline parses Lichess PGNs with `python-chess`, while live gameplay runs inside our custom `GameState` engine. Without a single canonical board-tensor representation, spatial move-index codec, and masked inference adapter shared across both representations, any coordinate orientation, castling-flag, en-passant, or promotion indexing mismatch will silently degrade playing strength or produce illegal moves at runtime.

## What Changes

- **Canonical side-to-move board tensor encoder (`18 x 8 x 8`)**: Add an orientation-normalized spatial board encoder (rank-mirrored when Black is to move) covering 12 piece planes, 4 relative castling-right planes, 1 legal en-passant target plane, and 1 normalized halfmove-clock plane for both `GameState` (runtime, without importing `python-chess`) and `chess.Board` (offline training/evaluation), plus compact bit-packed serialization helpers for dataset shards.
- **Spatial `(73 x 8 x 8)` move codec & legal-move masking**: Add an $O(1)$ bijective codec mapping canonical UCI moves (including queen promotions and knight/bishop/rook underpromotions) to `4,672` spatial action indices (`73` planes over `8 x 8` source squares) so convolutional policy heads preserve 2D board geometry, along with boolean legal-move mask builders for `GameState` and `chess.Board`.
- **Model-agnostic policy/value inference adapter**: Add a runtime inference wrapper that encodes a `GameState`, queries a pluggable predictor `(tensor, legal_mask) -> (policy_logits, wdl_value)`, masks illegal logits to $-\infty$, selects a legal `Move` via configurable temperature / top-$p$ / greedy sampling, and exposes predicted win/draw/loss probabilities.
- **Cross-engine encoding parity test suite**: Add `pytest` verification asserting bit-for-bit identical `(18, 8, 8)` tensors, `(4,672,)` legal move masks, and round-trip move decoding between `GameState` and `python-chess` across tactical FENs (castling, en passant, promotions, Black/White turns) and randomized game trajectories.

## Capabilities

### New Capabilities
- `board-tensor-encoding`: Canonical side-to-move-oriented `(18, 8, 8)` spatial board tensor encoding, compact shard bit-packing/unpacking, and bit-for-bit cross-engine tensor parity between the runtime game state and offline training boards.
- `move-action-codec`: Reversible `(73, 8, 8)` (`4,672`-action) canonical spatial move indexing, legal-move mask generation, and masked temperature-controlled move selection from policy/value model outputs.

### Modified Capabilities
<!-- None -->

## Impact

- **Prerequisites**: Implementation stacks on `techdebt/migrate-to-uv` (`numpy`, `pytest`, `chess`) and `engine-rule-and-parity-fixes` (`CastlingRights(wks, wqs, bks, bqs)`, `halfmoveClock`, legal en-passant detection, 5-character promotion UCI notation, and `GameState.from_fen()`).
- **New modules**: `src/ai/` (board encoder, spatial move codec, model-agnostic inference adapter, and isolated `python-chess` offline encoder helper).
- **Dependencies**: Moves `numpy>=2.0` from the `train`-only group into core runtime `dependencies` in `pyproject.toml` for tensor/mask construction; `python-chess` (`chess`) remains strictly in `train`/`dev` (never imported during normal Pygame startup).
- **Tests**: New `tests/test_board_encoding.py`, `tests/test_move_codec.py`, and `tests/test_inference_adapter.py`.

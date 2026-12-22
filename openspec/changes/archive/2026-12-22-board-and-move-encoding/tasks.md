# Tasks

## 1. Runtime Dependencies & Package Layout

- [x] 1.1 Promote `numpy>=2.0` into core `[project].dependencies` in `pyproject.toml`, refresh `uv.lock`, create `src/ai/__init__.py`, and verify `uv sync` succeeds and `python -c "import sys, src.ai; assert 'chess' not in sys.modules"` passes without importing `python-chess`

## 2. Canonical `(18, 8, 8)` Board Encoder & Compact Shard Packing

- [x] 2.1 Implement `encode_game_state(gs)` in `src/ai/board_encoder.py` producing the canonical side-to-move `(18, 8, 8)` `float32` tensor (rank-only vertical mirroring on Black's turn, 12 piece planes, 4 relative castling planes, legal-only en-passant target plane, and normalized `min(halfmoveClock, 100) / 100.0` plane) and verify plane values on White/Black, castling, and pinned/unpinned en-passant FENs via `pytest tests/test_board_encoding.py`
- [x] 2.2 Implement `pack_board_tensors(tensors)` and `unpack_board_tensors(packed)` (`(N, 137)` `uint8` format) in `src/ai/board_encoder.py` and verify round-trip accuracy (`max_abs_diff <= 1e-6` across halfmove clocks `0..150`) via `pytest tests/test_board_encoding.py`

## 3. Spatial `(73, 8, 8)` Move Action Codec & Legal Masking

- [x] 3.1 Implement precomputed `(73, 8, 8)` (`4,672`) canonical UCI lookup tables, rank-mirroring UCI helpers, `encode_uci_move(uci, white_to_move)`, position-aware `decode_move_index(index, gs)`, and `build_legal_move_mask(gs)` in `src/ai/move_codec.py`, verifying uniqueness across all legal moves, Black/White rank-mirror symmetry, queen promotions vs. non-pawn 8th-rank moves, and knight/bishop/rook underpromotions via `pytest tests/test_move_codec.py`

## 4. Offline `python-chess` Encoder & Model-Agnostic Inference Adapter

- [x] 4.1 Implement `encode_chess_board(board)` and `build_chess_legal_mask(board)` in `src/ai/offline_chess.py` (using `chess` from the `train`/`dev` group) and verify `src/ai/__init__.py` does not import `src.ai.offline_chess` at runtime via `pytest tests/test_board_encoding.py`
- [x] 4.2 Implement `PolicyValuePredictor` protocol, `AIMoveDecision` result dataclass, and `ChessAIAdapter.select_move(gs, temperature, top_p, rng)` in `src/ai/adapter.py` (masking illegal logits to `-inf`, supporting greedy `temperature == 0.0` and stochastic temperature/top-p sampling, and normalizing 3-way WDL value outputs), verifying illegal-logit rejection and deterministic/seeded sampling via `pytest tests/test_inference_adapter.py`

## 5. Cross-Engine Parity Integration Verification

- [x] 5.1 Add end-to-end cross-engine parity tests in `tests/test_encoding_parity.py` asserting bit-for-bit identical `(18, 8, 8)` `float32` tensors, identical `(4672,)` boolean legal-move masks, and 1-to-1 decoded UCI move round-trips between `GameState` and `chess.Board` across tactical benchmark FENs and $\ge 50$ seeded random playouts, verifying the full `pytest` suite passes

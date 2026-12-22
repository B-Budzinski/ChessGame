# Design

## Context

See `proposal.md` for motivation. This change bridges Milestone 1 (`engine-rule-and-parity-fixes`) and Milestone 3 (supervised Lichess SE-ResNet training on Apple Silicon `mps`). Two hard constraints govern the design:

1. **Runtime dependency isolation**: Normal Pygame execution (`uv run python main.py`) must not require `python-chess` (`chess`) or training-only packages (`zstandard`, `tqdm`). Tensor/mask operations use `numpy` (`float32` / `bool` / `uint8`), which converts zero-copy to PyTorch tensors during training and inference.
2. **Convolutional spatial equivariance**: Both the input board representation and the output policy representation must preserve the 2D `8 x 8` board grid so a compact convolutional ResNet (~1.9M parameters) can output move logits via a `1 x 1` `Conv2d(C, 73)` head rather than a dense `8192 -> 4672` linear layer (~38M parameters).

## Goals / Non-Goals

**Goals:**
- Define a single, deterministic `(18, 8, 8)` input layout and `(73, 8, 8)` (`4,672`) policy layout with bit-for-bit agreement between `GameState` and `chess.Board`.
- Support compact binary tensor packing (`137` bytes/position vs. `4,608` bytes raw `float32`) so multi-million-position Lichess shards fit comfortably in local SSD and 18 GB unified RAM.
- Provide a model-agnostic `ChessAIAdapter` usable with dummy/random predictors in tests today and PyTorch/MPS checkpoints in Milestones 3–5.

**Non-Goals:**
- Multi-step historical board-frame stacking (deliberately excluded so FEN-loaded positions and single-frame `GameState` snapshots carry zero history-drift bugs).
- Neural network architecture (`nn.Module`), checkpoint loading, or MCTS/multi-ply tree search (handled in the training and gameplay changes).
- Elo-conditioning input plane (deferred per v1 single-persona decision).

## Decisions

### 1. Rank-only vertical mirroring (`r' = 7 - r`, `c' = c`) on Black's turn
- **Choice**: Keep board coordinates in `(row, col)` where `col 0..7` always maps to files `a..h`. When `whiteToMove` is `True`, `row 0` is rank `8` and `row 7` is rank `1` (matching `GameState.board`'s native indexing). When `whiteToMove` is `False`, mirror ranks vertically (`canonical_row = 7 - row`, leaving `col` unchanged) and swap piece/castling perspectives. In UCI strings, rank mirroring swaps characters `'1'..'8' <-> '8'..'1'` while leaving file characters `'a'..'h'` untouched.
- **Rationale**: Unlike a 180-degree rotation (`c' = 7 - c`), rank-only mirroring keeps the king on column `4` (`e`-file), kingside castling moving toward column `6` (`g`-file), and queenside castling moving toward column `2` (`c`-file) for *both* White and Black. This aligns with `chess.square_mirror()` in `python-chess` and LCZero/Maia conventions.
- **Alternatives considered**:
  - *180-degree rotation*: Breaks kingside/queenside file symmetry (`e`-file becomes `d`-file on Black's turn).
  - *Fixed White perspective + side-to-move plane*: Forces the CNN to learn pawn advance directions and tactical motifs separately for White and Black, doubling sample/parameter requirements.

### 2. Fixed 18-plane layout with strict legal en-passant gating
- **Choice**: Order the `(18, 8, 8)` `float32` channels as:
  - `0..5`: Active player `[P, N, B, R, Q, K]` (`1.0` where present, `0.0` elsewhere)
  - `6..11`: Opponent `[P, N, B, R, Q, K]`
  - `12`: Active kingside castling right (all `1.0` or `0.0`)
  - `13`: Active queenside castling right
  - `14`: Opponent kingside castling right
  - `15`: Opponent queenside castling right
  - `16`: En-passant target square (`1.0` at `(canonical_ep_row, ep_col)` **only** when an active-side pawn has a strictly legal en-passant capture move; `0.0` otherwise)
  - `17`: Normalized halfmove clock (`min(halfmove_clock, 100) / 100.0` broadcast across `8 x 8`)
- **Rationale**: Gating plane `16` on *legal* en-passant availability (`chess.Board.has_legal_en_passant()` offline; presence of `move.isEnPassant` in `GameState.get_all_possible_moves()` at runtime) eliminates phantom en-passant signals when a double-pushed pawn has no adjacent enemy pawn or when the capturing pawn is horizontally/diagonally pinned to its king.

### 3. Compact 137-byte bit-packed shard format
- **Choice**: Pack planes `0..16` (all binary `0/1` planes, `17 * 64 = 1,088` bits) via `np.packbits(..., axis=-1)` into `136` `uint8` bytes, and append `uint8(min(halfmove_clock, 100))` as byte `136`, yielding a contiguous `(N, 137)` `uint8` record. Unpacking restores `(N, 18, 8, 8)` `float32` via vectorized `np.unpackbits` and division by `100.0`.
- **Rationale**: Shrinks 5M training positions from `~23.0 GB` (`float32`) to `~685 MB` on disk/memmap with zero precision loss on the clamped `[0, 100]` halfmove clock and negligible CPU overhead during PyTorch `DataLoader` batch collation.
- **Alternatives considered**: `float16` (`2,304` bytes/position, `11.5 GB` for 5M positions) or compressed `.npz` chunks (cannot be zero-copy memory-mapped with random access across epochs).

### 4. Precomputed `(73, 8, 8)` spatial action lookup tables via canonical UCI
- **Choice**: Define `VOCAB_SIZE = 73 * 8 * 8 = 4,672` flattened as `index = plane * 64 + from_row * 8 + from_col`:
  - **Planes `0..55` (Queen-like displacements)**: 8 directions `[(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]` $\times$ 7 step distances `1..7` (`plane = dir_idx * 7 + (dist - 1)`). Includes regular moves, castling (`(0, +2)` / `(0, -2)`), and queen promotions (`promo == 'q'`).
  - **Planes `56..63` (Knight jumps)**: 8 offsets `[(-2, -1), (-2, 1), (-1, 2), (1, 2), (2, 1), (2, -1), (1, -2), (-1, -2)]`.
  - **Planes `64..72` (Underpromotions)**: Active pawn moving `from_row = 1 -> to_row = 0` with `dc in (-1, 0, +1)` and `promo in ('n', 'b', 'r')`: `plane = 64 + (dc + 1) * 3 + promo_idx`.
  At module import, iterate all `(from_row, from_col)` and valid planes to populate `_CANONICAL_UCI_TO_INDEX: dict[str, int]` and `_INDEX_TO_CANONICAL_UCI: tuple[Optional[str], ...]`. Both `GameState` (`move.getChessNotation()`) and `python-chess` (`move.uci()`) convert through a 4-line rank-mirror helper on the UCI string and look up the precomputed dictionary in $O(1)$.
- **Rationale**: Using canonical UCI strings as the intermediate bridge guarantees that `GameState` and `python-chess` cannot diverge in index calculation once Milestone 1 guarantees UCI move-set parity, while keeping `(73, 8, 8)` memory layout directly compatible with `nn.Conv2d(channels, 73, 1).flatten(1)`.

### 5. Isolated module boundaries and `PolicyValuePredictor` protocol
- **Choice**: Split `src/ai/` into:
  - `src/ai/board_encoder.py`: `GameState` encoder + pack/unpack (`numpy` + `src.*` only).
  - `src/ai/move_codec.py`: `(73, 8, 8)` UCI lookup tables + `GameState` legal-move mask (`numpy` + `src.*` only).
  - `src/ai/adapter.py`: `PolicyValuePredictor` `Protocol` (`predict(board_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]`) and `ChessAIAdapter.select_move(gs, temperature=0.5, top_p=0.95, rng=None)` returning `AIMoveDecision(move, uci, action_index, probability, wdl_probs)`.
  - `src/ai/offline_chess.py`: `encode_chess_board(board)` and `build_chess_legal_mask(board)` importing `chess` (imported only by training/evaluation scripts and parity tests).
- **Rationale**: Enforces clean runtime vs. offline separation without duplicating plane constants or UCI index tables.

## Risks / Trade-offs

- **[Queen promotion UCI suffix handling]** → Standard UCI writes `e7e8q` (5 chars), whereas queen promotions share planes `0..55` with regular `1`-step moves from row `1` to row `0` (such as a rook or queen playing `e7e8`, 4 chars). Because only one piece can occupy a source square in any given position, `e7e8` and `e7e8q` are never simultaneously legal:
  - `_CANONICAL_UCI_TO_INDEX` maps both `"e7e8"` and `"e7e8q"` (for `row 1 -> row 0` displacements with `|dc| <= 1`) to the same index `plane * 64 + 1 * 8 + col`.
  - During decoding (`select_move` / `decode_move_index`), the codec resolves the index against the position's legal moves (or appends `'q'` when the active source square holds a pawn), keeping `index <-> legal move` strictly 1-to-1 in every legal chess position.
- **[`numpy` added to runtime dependencies]** → Adds ~15 MB wheel to `uv sync`. Mitigation: Prebuilt macOS ARM64 / Linux / Windows wheels exist for Python 3.12–3.13, and `numpy` is required anyway for runtime neural inference.

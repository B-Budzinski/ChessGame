"""Canonical side-to-move (18, 8, 8) board tensor encoder and compact shard packing.

Runtime module: strictly depends on ``numpy`` and ``src.*`` only (never ``chess``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.constants import Square
from src.game_engine import GameState

ENCODING_VERSION: int = 1
NUM_BOARD_PLANES: int = 18
BOARD_TENSOR_SHAPE: tuple[int, int, int] = (NUM_BOARD_PLANES, 8, 8)
PACKED_BINARY_BYTES: int = 136  # 17 binary planes * 64 squares / 8 bits
PACKED_BOARD_BYTES: int = 137  # 136 packed binary bytes + 1 uint8 halfmove byte
MAX_HALFMOVE_CLOCK: int = 100

# Plane index constants
PLANE_ACTIVE_PAWN: int = 0
PLANE_ACTIVE_KNIGHT: int = 1
PLANE_ACTIVE_BISHOP: int = 2
PLANE_ACTIVE_ROOK: int = 3
PLANE_ACTIVE_QUEEN: int = 4
PLANE_ACTIVE_KING: int = 5

PLANE_OPPONENT_PAWN: int = 6
PLANE_OPPONENT_KNIGHT: int = 7
PLANE_OPPONENT_BISHOP: int = 8
PLANE_OPPONENT_ROOK: int = 9
PLANE_OPPONENT_QUEEN: int = 10
PLANE_OPPONENT_KING: int = 11

PLANE_ACTIVE_CASTLE_KS: int = 12
PLANE_ACTIVE_CASTLE_QS: int = 13
PLANE_OPPONENT_CASTLE_KS: int = 14
PLANE_OPPONENT_CASTLE_QS: int = 15

PLANE_EN_PASSANT: int = 16
PLANE_HALFMOVE_CLOCK: int = 17

_WHITE_PLANE_MAP: dict[Square, int] = {
    Square.wp: PLANE_ACTIVE_PAWN,
    Square.wN: PLANE_ACTIVE_KNIGHT,
    Square.wB: PLANE_ACTIVE_BISHOP,
    Square.wR: PLANE_ACTIVE_ROOK,
    Square.wQ: PLANE_ACTIVE_QUEEN,
    Square.wK: PLANE_ACTIVE_KING,
    Square.bp: PLANE_OPPONENT_PAWN,
    Square.bN: PLANE_OPPONENT_KNIGHT,
    Square.bB: PLANE_OPPONENT_BISHOP,
    Square.bR: PLANE_OPPONENT_ROOK,
    Square.bQ: PLANE_OPPONENT_QUEEN,
    Square.bK: PLANE_OPPONENT_KING,
}

_BLACK_PLANE_MAP: dict[Square, int] = {
    Square.bp: PLANE_ACTIVE_PAWN,
    Square.bN: PLANE_ACTIVE_KNIGHT,
    Square.bB: PLANE_ACTIVE_BISHOP,
    Square.bR: PLANE_ACTIVE_ROOK,
    Square.bQ: PLANE_ACTIVE_QUEEN,
    Square.bK: PLANE_ACTIVE_KING,
    Square.wp: PLANE_OPPONENT_PAWN,
    Square.wN: PLANE_OPPONENT_KNIGHT,
    Square.wB: PLANE_OPPONENT_BISHOP,
    Square.wR: PLANE_OPPONENT_ROOK,
    Square.wQ: PLANE_OPPONENT_QUEEN,
    Square.wK: PLANE_OPPONENT_KING,
}


def canonical_row(row: int, white_to_move: bool) -> int:
    """Map an internal GameState row (0=rank 8 .. 7=rank 1) to active perspective."""
    return row if white_to_move else 7 - row


def encode_game_state(gs: GameState) -> np.ndarray:
    """Encode a GameState into a canonical side-to-move ``(18, 8, 8)`` ``float32`` tensor.

    Orientation:
    - Files ``a..h`` always map to columns ``0..7``.
    - Active player's home rank is always row ``7``; opponent's home rank is row ``0``
      (rank-only vertical mirror ``7 - row`` when Black is to move).
    """
    tensor = np.zeros(BOARD_TENSOR_SHAPE, dtype=np.float32)
    white_to_move = gs.whiteToMove
    plane_map = _WHITE_PLANE_MAP if white_to_move else _BLACK_PLANE_MAP

    board = gs.board
    for r in range(8):
        canon_r = r if white_to_move else 7 - r
        row = board[r]
        for c in range(8):
            sq = row[c]
            if sq != Square.EMPTY:
                tensor[plane_map[sq], canon_r, c] = 1.0

    cr = gs.castlingRights
    if white_to_move:
        active_ks, active_qs = cr.wks, cr.wqs
        opp_ks, opp_qs = cr.bks, cr.bqs
    else:
        active_ks, active_qs = cr.bks, cr.bqs
        opp_ks, opp_qs = cr.wks, cr.wqs

    if active_ks:
        tensor[PLANE_ACTIVE_CASTLE_KS, :, :] = 1.0
    if active_qs:
        tensor[PLANE_ACTIVE_CASTLE_QS, :, :] = 1.0
    if opp_ks:
        tensor[PLANE_OPPONENT_CASTLE_KS, :, :] = 1.0
    if opp_qs:
        tensor[PLANE_OPPONENT_CASTLE_QS, :, :] = 1.0

    if gs.enPassantPossible and gs._has_legal_en_passant():
        ep_row, ep_col = gs.enPassantPossible
        canon_ep_row = ep_row if white_to_move else 7 - ep_row
        tensor[PLANE_EN_PASSANT, canon_ep_row, ep_col] = 1.0

    clamped_hm = min(max(int(gs.halfmoveClock), 0), MAX_HALFMOVE_CLOCK)
    if clamped_hm > 0:
        tensor[PLANE_HALFMOVE_CLOCK, :, :] = np.float32(clamped_hm / 100.0)

    return tensor


def pack_board_tensors(tensors: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """Bit-pack ``(N, 18, 8, 8)`` board tensors into contiguous ``(N, 137)`` ``uint8`` rows.

    Bytes ``0..135`` hold ``np.packbits`` of binary planes ``0..16`` (``17 * 64 = 1088`` bits).
    Byte ``136`` holds ``uint8(round(clamp(plane_17, 0.0, 1.0) * 100))``.
    """
    arr = np.asarray(tensors, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1:] != BOARD_TENSOR_SHAPE:
        raise ValueError(
            f"Expected board tensors of shape (N, 18, 8, 8), got {arr.shape}"
        )

    n = arr.shape[0]
    packed = np.empty((n, PACKED_BOARD_BYTES), dtype=np.uint8)
    if n == 0:
        return packed

    binary_bits = (arr[:, :17, :, :].reshape(n, 17 * 64) > 0.5).astype(np.uint8)
    packed[:, :PACKED_BINARY_BYTES] = np.packbits(binary_bits, axis=-1)
    packed[:, PACKED_BINARY_BYTES] = np.clip(
        np.rint(arr[:, PLANE_HALFMOVE_CLOCK, 0, 0] * 100.0),
        0,
        MAX_HALFMOVE_CLOCK,
    ).astype(np.uint8)
    return packed


def unpack_board_tensors(packed: np.ndarray) -> np.ndarray:
    """Unpack ``(N, 137)`` ``uint8`` shard records back into ``(N, 18, 8, 8)`` ``float32``."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != PACKED_BOARD_BYTES:
        raise ValueError(
            f"Expected packed board array of shape (N, {PACKED_BOARD_BYTES}), got {arr.shape}"
        )

    n = arr.shape[0]
    tensors = np.empty((n, NUM_BOARD_PLANES, 8, 8), dtype=np.float32)
    if n == 0:
        return tensors

    unpacked_bits = np.unpackbits(arr[:, :PACKED_BINARY_BYTES], axis=-1)
    tensors[:, :17, :, :] = unpacked_bits.reshape(n, 17, 8, 8)
    hm_norm = (arr[:, PACKED_BINARY_BYTES].astype(np.float64) / 100.0).astype(
        np.float32
    )
    tensors[:, PLANE_HALFMOVE_CLOCK, :, :] = hm_norm[:, np.newaxis, np.newaxis]
    return tensors

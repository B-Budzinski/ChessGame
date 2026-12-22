"""Offline python-chess board encoder and legal-move mask helpers.

Training/evaluation/testing only: depends on ``chess`` (``python-chess``) from the
``train`` dependency group and MUST NOT be imported by runtime gameplay modules.
"""
from __future__ import annotations

import chess
import numpy as np

from src.ai.board_encoder import (
    BOARD_TENSOR_SHAPE,
    MAX_HALFMOVE_CLOCK,
    PLANE_ACTIVE_CASTLE_KS,
    PLANE_ACTIVE_CASTLE_QS,
    PLANE_EN_PASSANT,
    PLANE_HALFMOVE_CLOCK,
    PLANE_OPPONENT_CASTLE_KS,
    PLANE_OPPONENT_CASTLE_QS,
)
from src.ai.move_codec import (
    VOCAB_SIZE,
    decode_canonical_uci,
    encode_uci_move,
    mirror_uci_ranks,
)

_PIECE_TYPES: tuple[chess.PieceType, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def encode_chess_board(board: chess.Board) -> np.ndarray:
    """Encode a ``chess.Board`` into the canonical ``(18, 8, 8)`` ``float32`` tensor.

    Matches :func:`src.ai.board_encoder.encode_game_state` bit-for-bit on every valid
    chess position.
    """
    tensor = np.zeros(BOARD_TENSOR_SHAPE, dtype=np.float32)
    white_to_move = board.turn == chess.WHITE
    active_color = board.turn
    opp_color = not active_color

    for plane_offset, piece_type in enumerate(_PIECE_TYPES):
        active_mask = board.pieces_mask(piece_type, active_color)
        for sq in chess.scan_forward(active_mask):
            rank_idx = sq >> 3
            col = sq & 7
            canon_r = (7 - rank_idx) if white_to_move else rank_idx
            tensor[plane_offset, canon_r, col] = 1.0

        opp_mask = board.pieces_mask(piece_type, opp_color)
        for sq in chess.scan_forward(opp_mask):
            rank_idx = sq >> 3
            col = sq & 7
            canon_r = (7 - rank_idx) if white_to_move else rank_idx
            tensor[6 + plane_offset, canon_r, col] = 1.0

    if board.has_kingside_castling_rights(active_color):
        tensor[PLANE_ACTIVE_CASTLE_KS, :, :] = 1.0
    if board.has_queenside_castling_rights(active_color):
        tensor[PLANE_ACTIVE_CASTLE_QS, :, :] = 1.0
    if board.has_kingside_castling_rights(opp_color):
        tensor[PLANE_OPPONENT_CASTLE_KS, :, :] = 1.0
    if board.has_queenside_castling_rights(opp_color):
        tensor[PLANE_OPPONENT_CASTLE_QS, :, :] = 1.0

    if board.ep_square is not None and board.has_legal_en_passant():
        ep_rank = board.ep_square >> 3
        ep_col = board.ep_square & 7
        canon_ep_r = (7 - ep_rank) if white_to_move else ep_rank
        tensor[PLANE_EN_PASSANT, canon_ep_r, ep_col] = 1.0

    clamped_hm = min(max(int(board.halfmove_clock), 0), MAX_HALFMOVE_CLOCK)
    if clamped_hm > 0:
        tensor[PLANE_HALFMOVE_CLOCK, :, :] = np.float32(clamped_hm / 100.0)

    return tensor


def build_chess_legal_mask(board: chess.Board) -> np.ndarray:
    """Construct a ``(4672,)`` boolean legal-move mask from a ``chess.Board``."""
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    white_to_move = board.turn == chess.WHITE
    for move in board.legal_moves:
        idx = encode_uci_move(move.uci(), white_to_move=white_to_move)
        mask[idx] = True
    return mask


def decode_chess_move_index(index: int, board: chess.Board) -> str:
    """Decode a ``[0, 4672)`` action index back to active UCI against a ``chess.Board``."""
    if not (0 <= index < VOCAB_SIZE):
        raise ValueError(f"Action index out of range [0, {VOCAB_SIZE}): {index}")

    from_col = index % 8
    canon_from_row = (index // 8) % 8
    white_to_move = board.turn == chess.WHITE
    rank_idx = (7 - canon_from_row) if white_to_move else canon_from_row
    sq = chess.square(from_col, rank_idx)
    is_pawn = (
        board.piece_type_at(sq) == chess.PAWN and board.color_at(sq) == board.turn
    )

    canonical_uci = decode_canonical_uci(index, is_pawn_on_source=is_pawn)
    return canonical_uci if white_to_move else mirror_uci_ranks(canonical_uci)

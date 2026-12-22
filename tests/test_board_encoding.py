"""Unit tests for canonical (18, 8, 8) board tensor encoding and 137-byte packing."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from src.ai.board_encoder import (
    BOARD_TENSOR_SHAPE,
    PACKED_BOARD_BYTES,
    PLANE_ACTIVE_BISHOP,
    PLANE_ACTIVE_CASTLE_KS,
    PLANE_ACTIVE_CASTLE_QS,
    PLANE_ACTIVE_KING,
    PLANE_ACTIVE_KNIGHT,
    PLANE_ACTIVE_PAWN,
    PLANE_ACTIVE_QUEEN,
    PLANE_ACTIVE_ROOK,
    PLANE_EN_PASSANT,
    PLANE_HALFMOVE_CLOCK,
    PLANE_OPPONENT_CASTLE_KS,
    PLANE_OPPONENT_CASTLE_QS,
    PLANE_OPPONENT_KING,
    PLANE_OPPONENT_PAWN,
    encode_game_state,
    pack_board_tensors,
    unpack_board_tensors,
)
from src.game_engine import GameState


def test_starting_position_white_and_black_symmetry():
    """Active player's home rank is always row 7 with king on col 4 and rooks on 0, 7."""
    gs_white = GameState()
    t_white = encode_game_state(gs_white)
    assert t_white.shape == BOARD_TENSOR_SHAPE
    assert t_white.dtype == np.float32

    # White starting pieces on row 7 / pawns on row 6
    assert t_white[PLANE_ACTIVE_KING, 7, 4] == 1.0
    assert t_white[PLANE_ACTIVE_QUEEN, 7, 3] == 1.0
    assert t_white[PLANE_ACTIVE_ROOK, 7, 0] == 1.0
    assert t_white[PLANE_ACTIVE_ROOK, 7, 7] == 1.0
    assert t_white[PLANE_ACTIVE_KNIGHT, 7, 1] == 1.0
    assert t_white[PLANE_ACTIVE_KNIGHT, 7, 6] == 1.0
    assert t_white[PLANE_ACTIVE_BISHOP, 7, 2] == 1.0
    assert t_white[PLANE_ACTIVE_BISHOP, 7, 5] == 1.0
    assert np.all(t_white[PLANE_ACTIVE_PAWN, 6, :] == 1.0)
    assert t_white[PLANE_OPPONENT_KING, 0, 4] == 1.0
    assert np.all(t_white[PLANE_OPPONENT_PAWN, 1, :] == 1.0)

    # Mirror setup with Black to move from starting placement: identical active planes!
    gs_black = GameState.from_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
    )
    t_black = encode_game_state(gs_black)
    np.testing.assert_array_equal(t_white, t_black)

    # Spec scenario: after 1. e2e4, Black's unmoved home rank still sits at row 7,
    # king at (7, 4), kingside rook at (7, 7), and White's e4 pawn sits at canonical row 3, col 4.
    gs_after_e4 = GameState.from_fen(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    )
    t_after_e4 = encode_game_state(gs_after_e4)
    assert t_after_e4[PLANE_ACTIVE_KING, 7, 4] == 1.0
    assert t_after_e4[PLANE_ACTIVE_ROOK, 7, 7] == 1.0
    # e4 is rank 4 -> internal row 4 -> canonical row 7 - 4 = 3, col 4
    assert t_after_e4[PLANE_OPPONENT_PAWN, 3, 4] == 1.0


def test_castling_planes_swap_sides_on_blacks_turn():
    """White retains only K and Black retains only q on Black's turn -> planes 13 and 14 are 1."""
    gs = GameState.from_fen("r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1")
    tensor = encode_game_state(gs)

    assert np.all(tensor[PLANE_ACTIVE_CASTLE_KS] == 0.0)
    assert np.all(tensor[PLANE_ACTIVE_CASTLE_QS] == 1.0)
    assert np.all(tensor[PLANE_OPPONENT_CASTLE_KS] == 1.0)
    assert np.all(tensor[PLANE_OPPONENT_CASTLE_QS] == 0.0)

    # Same rights on White's turn -> planes 12 (active K) and 15 (opponent q) are 1.
    gs_white = GameState.from_fen("r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1")
    tensor_w = encode_game_state(gs_white)
    assert np.all(tensor_w[PLANE_ACTIVE_CASTLE_KS] == 1.0)
    assert np.all(tensor_w[PLANE_ACTIVE_CASTLE_QS] == 0.0)
    assert np.all(tensor_w[PLANE_OPPONENT_CASTLE_KS] == 0.0)
    assert np.all(tensor_w[PLANE_OPPONENT_CASTLE_QS] == 1.0)


def test_en_passant_plane_strictly_gated_on_legal_capture():
    """Plane 16 marks the EP target square iff an active pawn can legally capture en passant."""
    # 1. Phantom EP after 1. e2e4 (no Black pawn on d4/f4) -> all zeros
    gs_phantom = GameState.from_fen(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    )
    t_phantom = encode_game_state(gs_phantom)
    assert np.count_nonzero(t_phantom[PLANE_EN_PASSANT]) == 0

    # 2. Legal EP for White: White pawn on b5, Black just played c7-c5 (target c6 -> row 2, col 2)
    gs_legal_w = GameState.from_fen("4k3/8/8/1Pp5/8/8/8/4K3 w - c6 0 2")
    t_legal_w = encode_game_state(gs_legal_w)
    assert np.count_nonzero(t_legal_w[PLANE_EN_PASSANT]) == 1
    assert t_legal_w[PLANE_EN_PASSANT, 2, 2] == 1.0

    # 3. Legal EP for Black: Black pawn on d4, White played e2-e4 (target e3 -> internal row 5, col 4 -> canonical row 2, col 4)
    gs_legal_b = GameState.from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1")
    t_legal_b = encode_game_state(gs_legal_b)
    assert np.count_nonzero(t_legal_b[PLANE_EN_PASSANT]) == 1
    assert t_legal_b[PLANE_EN_PASSANT, 2, 4] == 1.0

    # 4. Horizontally pinned EP capture (removing both pawns on rank 4 exposes Black king on h4 to White queen on a4)
    gs_pinned_b = GameState.from_fen("8/8/8/8/Q2pP2k/8/8/4K3 b - e3 0 1")
    t_pinned_b = encode_game_state(gs_pinned_b)
    assert np.count_nonzero(t_pinned_b[PLANE_EN_PASSANT]) == 0


def test_halfmove_clock_normalization_and_clamping():
    """Plane 17 broadcasts min(halfmoveClock, 100) / 100.0 across 8x8."""
    gs_37 = GameState.from_fen("4k3/8/8/8/8/8/8/4K3 w - - 37 20")
    t_37 = encode_game_state(gs_37)
    assert np.allclose(t_37[PLANE_HALFMOVE_CLOCK], np.float32(0.37))

    gs_135 = GameState.from_fen("4k3/8/8/8/8/8/8/4K3 w - - 135 80")
    t_135 = encode_game_state(gs_135)
    assert np.all(t_135[PLANE_HALFMOVE_CLOCK] == np.float32(1.0))


def test_pack_and_unpack_round_trip_across_halfmove_clocks():
    """Packing to (N, 137) uint8 and unpacking restores (N, 18, 8, 8) within 1e-6."""
    tensors = []
    for hm in range(0, 151):
        side = "w" if hm % 2 == 0 else "b"
        ep = "c6" if (side == "w" and hm % 6 == 0) else "-"
        fen = f"r3k2r/8/8/1Pp5/8/8/8/R3K2R {side} KQkq {ep} {hm} 10"
        tensors.append(encode_game_state(GameState.from_fen(fen)))

    batch = np.stack(tensors, axis=0)
    packed = pack_board_tensors(batch)
    assert packed.shape == (151, PACKED_BOARD_BYTES)
    assert packed.dtype == np.uint8
    assert packed.flags["C_CONTIGUOUS"]

    # Clamped halfmove byte check
    assert packed[0, 136] == 0
    assert packed[73, 136] == 73
    assert packed[100, 136] == 100
    assert packed[150, 136] == 100

    unpacked = unpack_board_tensors(packed)
    assert unpacked.shape == batch.shape
    assert unpacked.dtype == np.float32
    max_abs_diff = float(np.max(np.abs(unpacked - batch)))
    assert max_abs_diff <= 1e-6

    # Empty batch edge case
    empty_packed = pack_board_tensors(np.empty((0, 18, 8, 8), dtype=np.float32))
    assert empty_packed.shape == (0, PACKED_BOARD_BYTES)
    empty_unpacked = unpack_board_tensors(empty_packed)
    assert empty_unpacked.shape == (0, 18, 8, 8)


def test_pack_unpack_reject_invalid_shapes():
    with pytest.raises(ValueError):
        pack_board_tensors(np.zeros((18, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        unpack_board_tensors(np.zeros((137,), dtype=np.uint8))


def test_runtime_ai_package_does_not_import_python_chess():
    """Importing src.ai and all runtime submodules in a fresh interpreter never loads chess."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.ai, src.ai.board_encoder, src.ai.move_codec, src.ai.adapter; "
                "assert 'chess' not in sys.modules; "
                "assert 'src.ai.offline_chess' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_offline_chess_encoder_matches_game_state_on_spot_fens():
    """Offline chess.Board encoder and mask builder match runtime encoders on key FENs."""
    import chess

    from src.ai.move_codec import build_legal_move_mask
    from src.ai.offline_chess import build_chess_legal_mask, encode_chess_board

    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k3/8/8/8/8/8/8/4K2R b Kq - 12 8",
        "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
        "8/8/8/8/Q2pP2k/8/8/4K3 b - e3 0 1",
    ]
    for fen in fens:
        gs = GameState.from_fen(fen)
        board = chess.Board(fen)
        np.testing.assert_array_equal(encode_game_state(gs), encode_chess_board(board))
        np.testing.assert_array_equal(
            build_legal_move_mask(gs), build_chess_legal_mask(board)
        )


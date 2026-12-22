"""End-to-end cross-engine encoding, legal-mask, and move-codec parity tests.

Verifies bit-for-bit agreement between runtime ``GameState`` encoders and offline
``python-chess`` encoders across tactical benchmark FENs and >= 50 seeded playouts.
"""
from __future__ import annotations

import random

import chess
import numpy as np
import pytest

from src.ai.adapter import ChessAIAdapter
from src.ai.board_encoder import (
    BOARD_TENSOR_SHAPE,
    encode_game_state,
    pack_board_tensors,
    unpack_board_tensors,
)
from src.ai.move_codec import (
    VOCAB_SIZE,
    build_legal_move_mask,
    decode_move_index,
    encode_uci_move,
)
from src.ai.offline_chess import (
    build_chess_legal_mask,
    decode_chess_move_index,
    encode_chess_board,
)
from src.game_engine import GameState
from tests.test_engine_parity import CURATED_FENS

EXTRA_TACTICAL_FENS = [
    # Black-to-move Kiwipete & asymmetric castling rights
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 7 12",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 19 15",
    "r3k2r/8/8/8/8/8/8/R3K2R w Qk - 42 30",
    # Legal vs. pinned en-passant for both White and Black
    "4k3/8/8/1Pp5/8/8/8/4K3 w - c6 0 2",
    "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
    "7k/8/8/K1pP3r/8/8/8/8 w - c6 0 1",
    # Multi-capture promotions & non-pawn 8th/1st-rank moves
    "2r1r2k/3P4/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/3p4/2R1R2K b - - 0 1",
    "7k/4R2P/8/8/8/8/8/4K3 w - - 14 40",
    "4k3/8/8/8/8/8/4r2p/7K b - - 14 40",
    # Halfmove clock > 100 clamping parity
    "7k/8/8/8/8/8/8/R3K3 b - - 127 75",
]

ALL_BENCHMARK_FENS = CURATED_FENS + EXTRA_TACTICAL_FENS


def assert_encoding_and_codec_parity(
    gs: GameState, board: chess.Board, context: str
) -> np.ndarray:
    """Assert bit-for-bit tensor parity, mask parity, and 1-to-1 move decode bijection."""
    t_gs = encode_game_state(gs)
    t_ref = encode_chess_board(board)

    assert t_gs.shape == BOARD_TENSOR_SHAPE and t_gs.dtype == np.float32
    assert t_ref.shape == BOARD_TENSOR_SHAPE and t_ref.dtype == np.float32
    assert np.array_equal(t_gs, t_ref), f"{context}: tensor values differ at {board.fen()}"
    assert t_gs.tobytes() == t_ref.tobytes(), f"{context}: tensor bytes differ at {board.fen()}"

    mask_gs = build_legal_move_mask(gs)
    mask_ref = build_chess_legal_mask(board)
    assert mask_gs.shape == (VOCAB_SIZE,) and mask_gs.dtype == bool
    assert mask_ref.shape == (VOCAB_SIZE,) and mask_ref.dtype == bool
    assert np.array_equal(mask_gs, mask_ref), f"{context}: legal mask mismatch at {board.fen()}"

    ref_ucis = {m.uci() for m in board.legal_moves}
    gs_ucis = {m.getChessNotation() for m in gs.get_all_possible_moves()}
    assert gs_ucis == ref_ucis
    assert int(np.count_nonzero(mask_gs)) == len(ref_ucis)

    decoded_from_gs: set[str] = set()
    for idx in np.flatnonzero(mask_gs):
        action_idx = int(idx)
        uci_gs = decode_move_index(action_idx, gs)
        uci_ref = decode_chess_move_index(action_idx, board)
        assert uci_gs == uci_ref, f"{context}: decode mismatch on index {action_idx}"
        assert encode_uci_move(uci_gs, white_to_move=gs.whiteToMove) == action_idx
        decoded_from_gs.add(uci_gs)

    assert decoded_from_gs == ref_ucis
    return t_gs


@pytest.mark.parametrize("fen", ALL_BENCHMARK_FENS)
def test_benchmark_fen_encoding_and_codec_parity(fen: str):
    gs = GameState.from_fen(fen)
    board = chess.Board(fen)
    assert_encoding_and_codec_parity(gs, board, f"FEN {fen}")


NUM_PLAYOUTS = 60
MAX_PLIES = 120


@pytest.mark.parametrize("seed", range(NUM_PLAYOUTS))
def test_seeded_random_playout_encoding_parity(seed: int):
    rng = random.Random(10_000 + seed)
    gs = GameState()
    board = chess.Board()

    trajectory_tensors = [assert_encoding_and_codec_parity(gs, board, f"seed {seed} ply 0")]

    for ply in range(1, MAX_PLIES + 1):
        if gs.checkmate or gs.draw or board.is_game_over():
            break

        legal_moves = gs.get_all_possible_moves()
        uci = rng.choice(sorted(m.uci() for m in board.legal_moves))
        chosen = next(m for m in legal_moves if m.getChessNotation() == uci)
        gs.makeMove(chosen)
        board.push_uci(uci)

        trajectory_tensors.append(
            assert_encoding_and_codec_parity(gs, board, f"seed {seed} ply {ply} ({uci})")
        )

        # Verify undo restores exact tensor & mask parity mid-game
        if ply == 20 and not (gs.checkmate or gs.draw):
            gs.undoMove()
            board.pop()
            assert_encoding_and_codec_parity(gs, board, f"seed {seed} ply {ply} undo")
            gs.makeMove(chosen)
            board.push_uci(uci)

    # Verify batch pack/unpack preserves the entire playout trajectory losslessly
    batch = np.stack(trajectory_tensors, axis=0)
    unpacked = unpack_board_tensors(pack_board_tensors(batch))
    assert float(np.max(np.abs(unpacked - batch))) <= 1e-6


def test_adapter_driven_playout_maintains_chess_board_parity():
    """Driving a full playout via ChessAIAdapter never produces an illegal move."""

    class RandomGaussianPredictor:
        def __init__(self, rng: np.random.Generator) -> None:
            self.rng = rng

        def predict(self, board_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            assert board_tensor.shape == BOARD_TENSOR_SHAPE
            logits = self.rng.standard_normal(VOCAB_SIZE).astype(np.float32) * 3.0
            wdl = self.rng.standard_normal(3).astype(np.float32)
            return logits, wdl

    np_rng = np.random.default_rng(2026)
    adapter = ChessAIAdapter(
        RandomGaussianPredictor(np_rng), temperature=0.7, top_p=0.95, rng=np_rng
    )

    gs = GameState()
    board = chess.Board()
    for ply in range(80):
        if gs.checkmate or gs.draw or board.is_game_over():
            break
        decision = adapter.select_move(gs)
        assert chess.Move.from_uci(decision.uci) in board.legal_moves
        gs.makeMove(decision.move)
        board.push_uci(decision.uci)
        assert_encoding_and_codec_parity(gs, board, f"adapter playout ply {ply + 1}")

"""Unit tests for the spatial (73, 8, 8) = 4,672 move action codec and legal masking."""
from __future__ import annotations

import numpy as np
import pytest

from src.ai.move_codec import (
    ACTION_GRID_SHAPE,
    NUM_ACTION_PLANES,
    VOCAB_SIZE,
    build_legal_move_mask,
    decode_move_index,
    encode_uci_move,
    mirror_uci_ranks,
)
from src.game_engine import GameState


def test_vocab_dimensions_and_spatial_index_formula():
    """Index equals plane * 64 + from_row * 8 + from_col on the (73, 8, 8) grid."""
    assert NUM_ACTION_PLANES == 73
    assert ACTION_GRID_SHAPE == (73, 8, 8)
    assert VOCAB_SIZE == 4672

    # White e2e4: from e2 -> canonical (row=6, col=4); dir=(-1, 0) (dir_idx=0), dist=2 -> plane=1
    idx_e2e4 = encode_uci_move("e2e4", white_to_move=True)
    assert idx_e2e4 == 1 * 64 + 6 * 8 + 4

    # White g1f3: from g1 -> canonical (row=7, col=6); offset=(-2, -1) (knight_idx=0) -> plane=56
    idx_g1f3 = encode_uci_move("g1f3", white_to_move=True)
    assert idx_g1f3 == 56 * 64 + 7 * 8 + 6


def test_black_white_rank_mirror_symmetry():
    """Black's e7e5 and a2a1n map to the exact same indices as White's e2e4 and a7a8n."""
    assert mirror_uci_ranks("e7e5") == "e2e4"
    assert mirror_uci_ranks("a2a1n") == "a7a8n"
    assert mirror_uci_ranks("e8g8") == "e1g1"
    assert mirror_uci_ranks("e8c8") == "e1c1"

    idx_white_e2e4 = encode_uci_move("e2e4", white_to_move=True)
    idx_black_e7e5 = encode_uci_move("e7e5", white_to_move=False)
    assert idx_white_e2e4 == idx_black_e7e5

    gs_black_start = GameState.from_fen(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    )
    assert decode_move_index(idx_black_e7e5, gs_black_start) == "e7e5"

    # Black underpromotion a2a1n round-trips identically
    gs_black_promo = GameState.from_fen("4k3/8/8/8/8/8/p7/4K3 b - - 0 1")
    idx_a2a1n = encode_uci_move("a2a1n", white_to_move=False)
    assert idx_a2a1n == encode_uci_move("a7a8n", white_to_move=True)
    assert decode_move_index(idx_a2a1n, gs_black_promo) == "a2a1n"


def test_all_four_promotion_types_distinct_and_disambiguated_from_non_pawn_moves():
    """q/r/b/n promotions map to 4 distinct indices, and e7e8q vs rook e7e8 decode by piece."""
    # White pawn on e7 with captures to d8 and f8 available
    gs_white_promo = GameState.from_fen("3n1b1k/4P3/8/8/8/8/8/4K3 w - - 0 1")
    for prefix in ("e7e8", "e7d8", "e7f8"):
        indices = [
            encode_uci_move(f"{prefix}{p}", white_to_move=True)
            for p in ("q", "r", "b", "n")
        ]
        assert len(set(indices)) == 4
        for p, idx in zip(("q", "r", "b", "n"), indices):
            assert 0 <= idx < VOCAB_SIZE
            assert decode_move_index(idx, gs_white_promo) == f"{prefix}{p}"

    # Non-pawn (rook) on e7 moving to e8 shares the 1-step North index with e7e8q,
    # and decodes to 4-char 'e7e8' when e7 holds a rook!
    gs_white_rook = GameState.from_fen("7k/4R3/8/8/8/8/8/4K3 w - - 0 1")
    idx_push = encode_uci_move("e7e8", white_to_move=True)
    assert idx_push == encode_uci_move("e7e8q", white_to_move=True)
    assert decode_move_index(idx_push, gs_white_rook) == "e7e8"
    assert decode_move_index(idx_push, gs_white_promo) == "e7e8q"

    # Same disambiguation for Black on e2 -> e1
    gs_black_promo = GameState.from_fen("4k3/8/8/8/8/8/4p3/7K b - - 0 1")
    gs_black_rook = GameState.from_fen("4k3/8/8/8/8/8/4r3/7K b - - 0 1")
    idx_b_push = encode_uci_move("e2e1q", white_to_move=False)
    assert idx_b_push == encode_uci_move("e2e1", white_to_move=False)
    assert decode_move_index(idx_b_push, gs_black_promo) == "e2e1q"
    assert decode_move_index(idx_b_push, gs_black_rook) == "e2e1"


def test_legal_move_mask_uniqueness_and_bijection_across_tactical_positions():
    """Every legal move in a position maps to a unique True bit and decodes back 1-to-1."""
    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "3n1b1k/4P3/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/1p4p1/R3K2R b KQ - 0 1",
        "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
    ]
    for fen in fens:
        gs = GameState.from_fen(fen)
        legal_moves = gs.get_all_possible_moves()
        legal_ucis = {m.getChessNotation() for m in legal_moves}

        mask = build_legal_move_mask(gs)
        assert mask.shape == (VOCAB_SIZE,)
        assert mask.dtype == bool
        assert int(np.count_nonzero(mask)) == len(legal_ucis)

        decoded_ucis = {
            decode_move_index(int(idx), gs) for idx in np.flatnonzero(mask)
        }
        assert decoded_ucis == legal_ucis


def test_invalid_uci_and_index_errors():
    with pytest.raises(ValueError):
        mirror_uci_ranks("e2")
    with pytest.raises(ValueError):
        encode_uci_move("e2f5", white_to_move=True)
    with pytest.raises(ValueError):
        encode_uci_move("e7e8k", white_to_move=True)
    with pytest.raises(ValueError):
        decode_move_index(-1, GameState())
    with pytest.raises(ValueError):
        decode_move_index(VOCAB_SIZE, GameState())
    # Off-board cell: plane 0 (1 step North) from canonical row 0, col 0
    with pytest.raises(ValueError):
        decode_move_index(0, GameState())

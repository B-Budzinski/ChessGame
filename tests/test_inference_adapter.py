"""Unit tests for PolicyValuePredictor, AIMoveDecision, and ChessAIAdapter."""
from __future__ import annotations

import random

import numpy as np
import pytest

from src.ai.adapter import (
    AIMoveDecision,
    ChessAIAdapter,
    PolicyValuePredictor,
    compute_masked_policy_probs,
    normalize_wdl_output,
)
from src.ai.board_encoder import BOARD_TENSOR_SHAPE
from src.ai.move_codec import VOCAB_SIZE, build_legal_move_mask, encode_uci_move
from src.game_engine import GameState


class FixedLogitPredictor:
    """Deterministic predictor returning caller-supplied logits and WDL vector."""

    def __init__(self, logits: np.ndarray, wdl: np.ndarray) -> None:
        self.logits = logits
        self.wdl = wdl
        self.last_board_shape: tuple[int, ...] | None = None

    def predict(self, board_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.last_board_shape = board_tensor.shape
        return self.logits.copy(), self.wdl.copy()


def test_illegal_high_logits_are_masked_to_zero_probability():
    """Even massive logits on illegal moves get zero probability and are never chosen."""
    gs = GameState()
    legal_mask = build_legal_move_mask(gs)

    logits = np.full(VOCAB_SIZE, 1000.0, dtype=np.float32)
    # Give every legal move negative logits, with e2e4 slightly higher (-1.0 vs -5.0)
    logits[legal_mask] = -5.0
    target_idx = encode_uci_move("e2e4", white_to_move=True)
    logits[target_idx] = -1.0

    probs = compute_masked_policy_probs(logits, legal_mask, temperature=1.0, top_p=1.0)
    assert np.all(probs[~legal_mask] == 0.0)
    assert np.isclose(np.sum(probs), 1.0)

    predictor = FixedLogitPredictor(logits, np.array([-1.0, 0.0, 2.0], dtype=np.float32))
    assert isinstance(predictor, PolicyValuePredictor)
    adapter = ChessAIAdapter(predictor, temperature=0.8, top_p=0.95)

    rng = np.random.default_rng(123)
    legal_ucis = {m.getChessNotation() for m in gs.get_all_possible_moves()}
    for _ in range(50):
        decision = adapter.select_move(gs, rng=rng)
        assert isinstance(decision, AIMoveDecision)
        assert decision.uci in legal_ucis
        assert decision.move.getChessNotation() == decision.uci
        assert legal_mask[decision.action_index]
        assert 0.0 < decision.probability <= 1.0


def test_zero_temperature_selects_highest_legal_logit_deterministically():
    """Greedy temperature=0.0 deterministically picks the legal move with maximum logit."""
    # Black to move with promotion and king moves
    gs = GameState.from_fen("4k3/8/8/8/8/8/1p6/4K3 b - - 0 1")
    legal_mask = build_legal_move_mask(gs)

    logits = np.linspace(-2.0, 2.0, VOCAB_SIZE, dtype=np.float32)
    logits[~legal_mask] = 9999.0  # Huge illegal logits must be ignored
    underpromo_idx = encode_uci_move("b2b1n", white_to_move=False)
    logits[underpromo_idx] = 42.0

    wdl_logits = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    predictor = FixedLogitPredictor(logits, wdl_logits)
    adapter = ChessAIAdapter(predictor)

    decision = adapter.select_move(gs, temperature=0.0)
    assert predictor.last_board_shape == BOARD_TENSOR_SHAPE
    assert decision.uci == "b2b1n"
    assert decision.action_index == underpromo_idx
    assert decision.probability == 1.0
    assert decision.wdl_probs.shape == (3,)
    assert decision.wdl_probs.dtype == np.float32
    assert np.isclose(float(np.sum(decision.wdl_probs)), 1.0, atol=1e-6)
    assert decision.wdl_probs[2] > decision.wdl_probs[1] > decision.wdl_probs[0]


def test_seeded_temperature_and_top_p_sampling_reproducibility():
    """Seeded sampling reproduces exact move sequences and respects nucleus top_p cutoff."""
    gs = GameState()
    legal_mask = build_legal_move_mask(gs)
    logits = np.full(VOCAB_SIZE, -10.0, dtype=np.float32)

    idx_e4 = encode_uci_move("e2e4", white_to_move=True)
    idx_d4 = encode_uci_move("d2d4", white_to_move=True)
    idx_nf3 = encode_uci_move("g1f3", white_to_move=True)
    # Give e2e4 and d2d4 ~95%+ combined mass at T=1.0 so top_p=0.90 prunes the tail
    logits[idx_e4] = 4.0
    logits[idx_d4] = 3.5
    logits[idx_nf3] = 0.0

    probs_top_p = compute_masked_policy_probs(
        logits, legal_mask, temperature=1.0, top_p=0.90
    )
    nonzero = set(np.flatnonzero(probs_top_p > 0.0).tolist())
    assert nonzero == {idx_e4, idx_d4}

    predictor = FixedLogitPredictor(
        logits, np.array([0.15, 0.25, 0.60], dtype=np.float32)
    )
    adapter = ChessAIAdapter(predictor, temperature=1.0, top_p=0.90)

    # Already-normalized WDL probabilities are preserved without double-softmax distortion
    d0 = adapter.select_move(gs, rng=np.random.default_rng(7))
    np.testing.assert_allclose(d0.wdl_probs, [0.15, 0.25, 0.60], atol=1e-6)

    # Reproducibility across identical numpy Generator seeds and stdlib random.Random seeds
    seq_a = [
        adapter.select_move(gs, rng=rng_a).uci
        for rng_a in [np.random.default_rng(99)]
        for _ in range(25)
    ]
    seq_b = [
        adapter.select_move(gs, rng=rng_b).uci
        for rng_b in [np.random.default_rng(99)]
        for _ in range(25)
    ]
    assert seq_a == seq_b
    assert set(seq_a) == {"e2e4", "d2d4"}

    py_a = [
        adapter.select_move(gs, rng=py_rng).uci
        for py_rng in [random.Random(99)]
        for _ in range(15)
    ]
    py_b = [
        adapter.select_move(gs, rng=py_rng).uci
        for py_rng in [random.Random(99)]
        for _ in range(15)
    ]
    assert py_a == py_b


def test_terminal_position_and_invalid_hyperparameters_raise_value_error():
    logits = np.zeros(VOCAB_SIZE, dtype=np.float32)
    wdl = np.zeros(3, dtype=np.float32)
    adapter = ChessAIAdapter(FixedLogitPredictor(logits, wdl))

    # Fool's mate checkmate position
    gs_mate = GameState.from_fen(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )
    with pytest.raises(ValueError):
        adapter.select_move(gs_mate)

    with pytest.raises(ValueError):
        adapter.select_move(GameState(), temperature=-0.1)
    with pytest.raises(ValueError):
        adapter.select_move(GameState(), top_p=0.0)
    with pytest.raises(ValueError):
        normalize_wdl_output(np.array([1.0, 2.0]))

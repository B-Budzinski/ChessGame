"""Held-out human move-matching and outcome-calibration metrics for a checkpoint.

Offline only: depends on ``torch`` and ``chess`` and MUST NOT be imported by gameplay.
"""
from __future__ import annotations

from typing import Any

import chess
import numpy as np
import torch
from tqdm import tqdm

from src.ai.adapter import ChessAIAdapter
from src.ai.board_encoder import (
    BOARD_TENSOR_SHAPE,
    PLANE_ACTIVE_CASTLE_KS,
    PLANE_ACTIVE_CASTLE_QS,
    PLANE_EN_PASSANT,
    PLANE_HALFMOVE_CLOCK,
    PLANE_OPPONENT_CASTLE_KS,
    PLANE_OPPONENT_CASTLE_QS,
)
from src.ai.dataset import PackedChessDataset
from src.ai.model import TorchPolicyValuePredictor
from src.ai.offline_chess import build_chess_legal_mask
from src.game_engine import GameState

PHASES: tuple[str, str, str] = ("opening", "middlegame", "endgame")
TOP_KS: tuple[int, ...] = (1, 3, 5)

_CASTLING_ROOKS: tuple[tuple[int, int], ...] = (
    (PLANE_ACTIVE_CASTLE_KS, chess.BB_H1),
    (PLANE_ACTIVE_CASTLE_QS, chess.BB_A1),
    (PLANE_OPPONENT_CASTLE_KS, chess.BB_H8),
    (PLANE_OPPONENT_CASTLE_QS, chess.BB_A8),
)


def _check_batch(tensors: np.ndarray) -> np.ndarray:
    arr = np.asarray(tensors)
    if arr.ndim != 4 or arr.shape[1:] != BOARD_TENSOR_SHAPE:
        raise ValueError(f"Expected board tensors of shape (N, 18, 8, 8), got {arr.shape}")
    return arr


def boards_from_tensors(tensors: np.ndarray) -> list[chess.Board]:
    """Rebuild ``(N, 18, 8, 8)`` canonical tensors as White-to-move ``chess.Board`` objects.

    The side to move always becomes White. A Black-to-move source position therefore comes
    back as its rank mirror, which is the frame the stored action indices already use.
    """
    arr = _check_batch(tensors)
    # Row 0 is rank 8, so reversing the rows puts a1 at bit 0 as python-chess expects.
    bits = arr[:, :PLANE_HALFMOVE_CLOCK, ::-1, :].reshape(len(arr), PLANE_HALFMOVE_CLOCK, 64)
    packed = np.packbits(bits > 0.5, axis=-1, bitorder="little")
    bitboards = packed.view("<u8")[..., 0].tolist()
    clocks = np.rint(arr[:, PLANE_HALFMOVE_CLOCK, 0, 0] * 100.0).astype(int).tolist()

    boards = []
    for masks, clock in zip(bitboards, clocks):
        board = chess.Board(None)
        white, black = masks[0:6], masks[6:12]
        board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings = (
            ours | theirs for ours, theirs in zip(white, black)
        )
        for mask in white:
            board.occupied_co[chess.WHITE] |= mask
        for mask in black:
            board.occupied_co[chess.BLACK] |= mask
        board.occupied = board.occupied_co[chess.WHITE] | board.occupied_co[chess.BLACK]
        for plane, rook in _CASTLING_ROOKS:
            if masks[plane]:
                board.castling_rights |= rook
        if masks[PLANE_EN_PASSANT]:
            board.ep_square = chess.lsb(masks[PLANE_EN_PASSANT])
        board.halfmove_clock = clock
        boards.append(board)
    return boards


def classify_phases(tensors: np.ndarray) -> np.ndarray:
    """Return an index into :data:`PHASES` for each ``(18, 8, 8)`` tensor."""
    pieces = _check_batch(tensors)[:, :12] > 0.5
    counts = pieces.sum(axis=(2, 3))
    total = counts.sum(axis=1)
    major_minor = counts[:, 1:5].sum(axis=1) + counts[:, 7:11].sum(axis=1)
    unmoved_minors = (
        pieces[:, 1, 7][:, [1, 6]].sum(axis=1)
        + pieces[:, 2, 7][:, [2, 5]].sum(axis=1)
        + pieces[:, 7, 0][:, [1, 6]].sum(axis=1)
        + pieces[:, 8, 0][:, [2, 5]].sum(axis=1)
    )
    return np.select(
        [major_minor <= 6, (total >= 30) & (unmoved_minors >= 4)],
        [PHASES.index("endgame"), PHASES.index("opening")],
        default=PHASES.index("middlegame"),
    )


def masked_policy_scores(
    logits: np.ndarray, legal_masks: np.ndarray, actions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each played move's ``(rank, negative log-likelihood)`` among legal moves.

    Rank 0 is the model's favourite. Equal logits rank by action index, as ``argmax`` does
    in play, so a model that cannot tell moves apart gets no credit for it.
    """
    logits = np.asarray(logits, dtype=np.float64)
    masks = np.asarray(legal_masks, dtype=bool)
    actions = np.asarray(actions, dtype=np.int64)
    rows = np.arange(len(actions))
    illegal = np.flatnonzero(~masks[rows, actions])
    if illegal.size:
        row = int(illegal[0])
        raise ValueError(
            f"Recorded move (action {actions[row]}, batch row {row}) is illegal in its position"
        )
    if not np.isfinite(logits[masks]).all():
        raise ValueError("Policy logits on legal moves must be finite")

    legal_logits = np.where(masks, logits, -np.inf)
    played = legal_logits[rows, actions]
    ahead = legal_logits > played[:, None]
    tied_before = (legal_logits == played[:, None]) & (
        np.arange(logits.shape[1]) < actions[:, None]
    )
    ranks = (ahead | tied_before).sum(axis=1)

    best = legal_logits.max(axis=1)
    log_total = best + np.log(np.exp(legal_logits - best[:, None]).sum(axis=1))
    return ranks, log_total - played


def wdl_scores(probs: np.ndarray, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample ``(correct, Brier score in [0, 2])`` for Loss/Draw/Win rows."""
    probs = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(probs).all():
        raise ValueError("Win/draw/loss probabilities must be finite")
    outcomes = np.asarray(outcomes, dtype=np.int64)
    correct = probs.argmax(axis=1) == outcomes
    brier = ((probs - np.eye(3)[outcomes]) ** 2).sum(axis=1)
    return correct, brier


def _search_rank(adapter: ChessAIAdapter, board: chess.Board, action: int) -> int:
    """Rank of ``action`` by visit count, with ties broken by policy probability."""
    indices, result = adapter.search(GameState.from_fen(board.fen(en_passant="fen")))
    return [indices[position] for position in result.ranking].index(action)


def evaluate_dataset(
    predictor: TorchPolicyValuePredictor,
    dataset: PackedChessDataset,
    max_samples: int = 100_000,
    batch_size: int = 1024,
    seed: int = 42,
    show_progress: bool = False,
    simulations: int = 0,
) -> dict[str, Any]:
    """Score ``predictor`` on ``dataset``, overall and per game phase.

    ``max_samples=0`` uses every position. Otherwise a seeded random subset is drawn, since
    shards are in archive order. A phase without positions has count 0 and ``None`` metrics.

    With ``simulations``, moves are ranked by a search of that size from each position. The
    policy loss and the outcome scores still describe the network's own estimates.
    """
    if max_samples < 0 or batch_size < 1:
        raise ValueError("max_samples must be >= 0 and batch_size must be >= 1")
    if len(dataset) == 0:
        raise ValueError(f"Split {dataset.split!r} in {dataset.dataset_dir} has no positions")

    order = np.arange(len(dataset))
    if 0 < max_samples < len(dataset):
        rng = np.random.default_rng(seed)
        order = np.sort(rng.choice(len(dataset), size=max_samples, replace=False))

    adapter = ChessAIAdapter(predictor, simulations=simulations)
    columns: list[np.ndarray] = []
    phases: list[np.ndarray] = []
    with tqdm(total=len(order), unit="pos", disable=not show_progress) as progress:
        for start in range(0, len(order), batch_size):
            boards, actions, outcomes = dataset.get_batch_tensors(order[start : start + batch_size])
            with torch.inference_mode():
                policy_logits, wdl_logits = predictor.model(boards.to(predictor.device))
                logits = policy_logits.float().cpu().numpy()
                wdl_probs = torch.softmax(wdl_logits.float(), dim=1).cpu().numpy()

            tensors = boards.numpy()
            positions = boards_from_tensors(tensors)
            masks = np.stack([build_chess_legal_mask(board) for board in positions])
            ranks, nll = masked_policy_scores(logits, masks, actions.numpy())
            if simulations:
                for row, (board, action) in enumerate(zip(positions, actions.tolist())):
                    ranks[row] = _search_rank(adapter, board, action)
                    progress.update()
            correct, brier = wdl_scores(wdl_probs, outcomes.numpy())
            columns.append(np.column_stack([*(ranks < k for k in TOP_KS), nll, correct, brier]))
            phases.append(classify_phases(tensors))
            if not simulations:
                progress.update(len(tensors))

    scores, phase_ids = np.concatenate(columns), np.concatenate(phases)
    return {
        "split": dataset.split,
        "split_positions": len(dataset),
        "overall": _summarize(scores),
        "phases": {
            name: _summarize(scores[phase_ids == index]) for index, name in enumerate(PHASES)
        },
    }


def _summarize(scores: np.ndarray) -> dict[str, Any]:
    names = [*(f"top{k}" for k in TOP_KS), "policy_nll", "wdl_accuracy", "wdl_brier"]
    means = scores.mean(axis=0).tolist() if len(scores) else [None] * len(names)
    return {"positions": len(scores), **dict(zip(names, means))}

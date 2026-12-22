"""Model-agnostic policy/value inference adapter with legal-move logit masking.

Runtime module: strictly depends on ``numpy`` and ``src.*`` only (never ``chess``).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import threading
from typing import Protocol, runtime_checkable

import numpy as np

from src.ai.board_encoder import encode_game_state
from src.ai.move_codec import VOCAB_SIZE, decode_move_index, encode_uci_move
from src.ai.search import Evaluation, SearchResult, run_search
from src.game_engine import GameState
from src.moves import Move


@runtime_checkable
class PolicyValuePredictor(Protocol):
    """Pluggable policy/value model interface for single-position inference."""

    def predict(self, board_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict raw ``(4672,)`` policy logits and ``(3,)`` ``[Loss, Draw, Win]`` value."""
        ...


@dataclass(frozen=True)
class AIMoveDecision:
    """Selected legal move alongside action metadata and active-perspective WDL probs."""

    move: Move
    uci: str
    action_index: int
    probability: float
    wdl_probs: np.ndarray


def normalize_wdl_output(wdl_output: np.ndarray) -> np.ndarray:
    """Normalize a 3-way ``[Loss, Draw, Win]`` vector (logits or probabilities) to sum to 1."""
    arr = np.asarray(wdl_output, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3-way WDL vector of shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("WDL output contains non-finite values")

    # Preserve already-normalized probability vectors without applying a second softmax.
    total = float(np.sum(arr))
    if np.all(arr >= 0.0) and abs(total - 1.0) <= 1e-4 and total > 0.0:
        probs = arr / total
        return probs.astype(np.float32)

    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)
    return probs.astype(np.float32)


def compute_masked_policy_probs(
    policy_logits: np.ndarray,
    legal_mask: np.ndarray,
    temperature: float = 0.5,
    top_p: float = 0.95,
) -> np.ndarray:
    """Mask illegal action indices to ``-inf`` and compute sampling probabilities."""
    logits = np.asarray(policy_logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    if logits.shape != (VOCAB_SIZE,):
        raise ValueError(
            f"Expected policy_logits of shape ({VOCAB_SIZE},), got {logits.shape}"
        )
    if mask.shape != (VOCAB_SIZE,):
        raise ValueError(
            f"Expected legal_mask of shape ({VOCAB_SIZE},), got {mask.shape}"
        )
    if not np.any(mask):
        raise ValueError("Cannot mask policy logits when legal_mask has no legal moves")
    if temperature < 0.0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")
    if not (0.0 < top_p <= 1.0) or not np.isfinite(top_p):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

    legal_logits = logits[mask]
    if not np.all(np.isfinite(legal_logits)):
        raise ValueError("Policy logits on legal moves must be finite")

    masked_logits = np.where(mask, logits, -np.inf)

    if temperature == 0.0:
        best_idx = int(np.argmax(masked_logits))
        probs = np.zeros(VOCAB_SIZE, dtype=np.float64)
        probs[best_idx] = 1.0
        return probs

    max_legal = float(np.max(legal_logits))
    scaled = np.where(mask, (masked_logits - max_legal) / float(temperature), -np.inf)
    probs = np.where(mask, np.exp(scaled), 0.0)
    probs /= np.sum(probs)

    if top_p < 1.0:
        legal_indices = np.flatnonzero(mask)
        order = np.argsort(-probs[legal_indices], kind="mergesort")
        sorted_indices = legal_indices[order]
        sorted_probs = probs[sorted_indices]
        cumulative = np.cumsum(sorted_probs)

        keep = np.ones(len(sorted_probs), dtype=bool)
        keep[1:] = cumulative[:-1] < top_p
        kept_indices = sorted_indices[keep]

        filtered = np.zeros(VOCAB_SIZE, dtype=np.float64)
        filtered[kept_indices] = probs[kept_indices]
        filtered /= np.sum(filtered)
        probs = filtered

    return probs


def _action_indices(gs: GameState, moves: list[Move]) -> list[int]:
    return [encode_uci_move(m.getChessNotation(), white_to_move=gs.whiteToMove) for m in moves]


def _gives_checkmate(gs: GameState, move: Move) -> bool:
    """Whether the legal ``move`` ends the game by checkmate. Leaves ``gs`` as it was."""
    gs.makeMove(move)
    try:
        return gs.checkmate
    finally:
        gs.undoMove()


def _priors(policy_logits: np.ndarray, legal_indices: list[int]) -> np.ndarray:
    """Softmax over the legal moves only, in the order of ``legal_indices``."""
    logits = np.asarray(policy_logits, dtype=np.float64)[legal_indices]
    if not np.all(np.isfinite(logits)):
        raise ValueError("Policy logits on legal moves must be finite")
    priors = np.exp(logits - logits.max())
    return priors / priors.sum()


class ChessAIAdapter:
    """Runtime wrapper connecting a :class:`PolicyValuePredictor` to :class:`GameState`."""

    def __init__(
        self,
        predictor: PolicyValuePredictor,
        temperature: float = 0.5,
        top_p: float = 0.95,
        rng: np.random.Generator | random.Random | None = None,
        simulations: int = 0,
    ) -> None:
        if temperature < 0.0 or not np.isfinite(temperature):
            raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")
        if not (0.0 < top_p <= 1.0) or not np.isfinite(top_p):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
        if simulations < 0:
            raise ValueError(f"simulations must be >= 0, got {simulations}")

        self.predictor = predictor
        self.simulations = simulations
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self._rng: np.random.Generator | random.Random = (
            np.random.default_rng() if rng is None else rng
        )

    def _predict(self, gs: GameState) -> tuple[np.ndarray, np.ndarray]:
        policy_logits, wdl_raw = self.predictor.predict(encode_game_state(gs))
        return policy_logits, normalize_wdl_output(wdl_raw)

    def _evaluate(self, gs: GameState) -> Evaluation:
        moves = gs.get_all_possible_moves()
        policy_logits, wdl_probs = self._predict(gs)
        return Evaluation(moves, _priors(policy_logits, _action_indices(gs, moves)), wdl_probs)

    def search(self, gs: GameState) -> tuple[list[int], SearchResult]:
        """Search a non-terminal position; return its legal action indices and the result."""
        root = self._evaluate(gs)
        result = run_search(gs, root, self._evaluate, self.simulations)
        return _action_indices(gs, root.moves), result

    def select_move(
        self,
        gs: GameState,
        temperature: float | None = None,
        top_p: float | None = None,
        rng: np.random.Generator | random.Random | None = None,
        stop: threading.Event | None = None,
    ) -> AIMoveDecision:
        """Play the highest-logit mate in one if there is one, else sample a legal :class:`Move`.

        Moves are sampled from the policy, or from the visit counts of a search when
        ``simulations`` is positive. Setting ``stop`` ends that search early with
        :class:`~src.ai.search.SearchCancelled`. ``gs`` is explored in place and restored
        before returning.
        """
        legal_moves = gs.get_all_possible_moves()
        if gs.checkmate or gs.stalemate or not legal_moves:
            raise ValueError("Cannot select an AI move in a terminal position with no legal moves")

        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_top_p = self.top_p if top_p is None else float(top_p)
        active_rng = self._rng if rng is None else rng

        legal_indices = _action_indices(gs, legal_moves)
        index_to_move = dict(zip(legal_indices, legal_moves))
        legal_mask = np.zeros(VOCAB_SIZE, dtype=bool)
        legal_mask[legal_indices] = True

        policy_logits, wdl_probs = self._predict(gs)
        probs = compute_masked_policy_probs(
            policy_logits,
            legal_mask,
            temperature=eff_temp,
            top_p=eff_top_p,
        )

        mating_indices = [idx for idx, move in index_to_move.items() if _gives_checkmate(gs, move)]
        if not mating_indices and self.simulations > 0:
            root = Evaluation(legal_moves, _priors(policy_logits, legal_indices), wdl_probs)
            result = run_search(gs, root, self._evaluate, self.simulations, stop)
            wdl_probs = normalize_wdl_output(result.wdl)
            if eff_temp == 0.0:
                probs = np.zeros(VOCAB_SIZE)
                probs[legal_indices[result.ranking[0]]] = 1.0
            else:
                weights = np.zeros(VOCAB_SIZE)
                weights[legal_indices] = result.weights
                # Log-counts as logits: the softmax then samples from visits ** (1 / temperature).
                probs = compute_masked_policy_probs(
                    np.log(np.maximum(weights, 1.0)),
                    weights > 0,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                )

        if mating_indices:
            action_index = max(mating_indices, key=lambda idx: policy_logits[idx])
            probability = 1.0
        elif eff_temp == 0.0:
            action_index = int(np.argmax(probs))
            probability = float(probs[action_index])
        else:
            nonzero_indices = np.flatnonzero(probs > 0.0)
            nonzero_probs = probs[nonzero_indices]
            cdf = np.cumsum(nonzero_probs)
            cdf[-1] = 1.0
            u = float(active_rng.random())
            choice_pos = min(
                int(np.searchsorted(cdf, u, side="right")),
                len(nonzero_indices) - 1,
            )
            action_index = int(nonzero_indices[choice_pos])
            probability = float(probs[action_index])

        selected_move = index_to_move[action_index]
        decoded_uci = decode_move_index(action_index, gs)
        assert selected_move.getChessNotation() == decoded_uci

        return AIMoveDecision(
            move=selected_move,
            uci=decoded_uci,
            action_index=action_index,
            probability=probability,
            wdl_probs=wdl_probs,
        )

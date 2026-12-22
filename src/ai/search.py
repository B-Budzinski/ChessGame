"""PUCT tree search over :class:`GameState`, guided by a policy/value estimate.

Runtime module: strictly depends on ``numpy`` and ``src.*`` only (never ``chess``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import threading

import numpy as np

from src.game_engine import GameState
from src.moves import Move

C_PUCT = 1.5
UNVISITED_PENALTY = 0.2  # Unvisited moves are valued this much below their parent's average.

_CHECKMATED = np.array([1.0, 0.0, 0.0])
_DRAW = np.array([0.0, 1.0, 0.0])


class SearchCancelled(Exception):
    """The search was stopped before it used its budget."""


@dataclass(frozen=True)
class Evaluation:
    """The network's view of a position, for the side to move.

    ``priors`` holds one probability per entry of ``moves``; ``wdl`` is ``[Loss, Draw, Win]``.
    """

    moves: list[Move]
    priors: np.ndarray
    wdl: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    """What the search found about the root; arrays follow the order of its ``moves``."""

    visits: np.ndarray
    lost: np.ndarray  # Moves that must not be played: they allow a mate, and others may not.
    wdl: np.ndarray  # Average [Loss, Draw, Win] for the side to move.
    ranking: np.ndarray  # Move positions, most visited first; ties by prior, lost moves last.

    @property
    def weights(self) -> np.ndarray:
        """Visits to sample the move from: none for lost moves, and never zero everywhere."""
        weights = np.where(self.lost, 0, self.visits)
        if not weights.any():  # Only lost moves were visited.
            weights[self.ranking[0]] = 1
        return weights


class _Node:
    """A position, with statistics for each of its moves seen by the side to move."""

    __slots__ = ("moves", "priors", "wdl", "visits", "wdl_sums", "children", "allows_mate")

    def __init__(self, evaluation: Evaluation) -> None:
        count = len(evaluation.moves)
        self.moves = evaluation.moves
        self.priors = evaluation.priors
        self.wdl = evaluation.wdl
        self.visits = np.zeros(count, dtype=np.int64)
        self.wdl_sums = np.zeros((count, 3))
        self.children: list[_Node | None] = [None] * count
        self.allows_mate = np.zeros(count, dtype=bool)  # As far as the search has found.

    def lost(self) -> np.ndarray:
        """Moves to avoid because they allow mate; none if every move does."""
        return self.allows_mate & ~self.allows_mate.all()

    def select(self) -> int:
        """Position of the move with the best mix of average value and exploration bonus."""
        total = int(self.visits.sum())
        value_sums = self.wdl_sums[:, 2] - self.wdl_sums[:, 0]
        average = value_sums.sum() / total if total else 0.0
        values = np.where(
            self.visits > 0,
            value_sums / np.maximum(self.visits, 1),
            average - UNVISITED_PENALTY,
        )
        bonus = C_PUCT * self.priors * math.sqrt(total + 1) / (1 + self.visits)
        return int(np.argmax(np.where(self.lost(), -np.inf, values + bonus)))


def _finished(wdl: np.ndarray) -> _Node:
    return _Node(Evaluation([], np.zeros(0), wdl))


def _expand(gs: GameState, evaluate: Callable[[GameState], Evaluation]) -> _Node:
    if gs.checkmate:
        return _finished(_CHECKMATED)
    if gs.draw:
        return _finished(_DRAW)
    return _Node(evaluate(gs))


def run_search(
    gs: GameState,
    root: Evaluation,
    evaluate: Callable[[GameState], Evaluation],
    simulations: int,
    stop: threading.Event | None = None,
) -> SearchResult:
    """Look ahead from ``gs``, calling ``evaluate`` at most ``simulations`` times.

    ``root`` is the evaluation of ``gs`` itself. ``gs`` is explored in place and restored
    before returning. Raises :class:`SearchCancelled` soon after ``stop`` is set.
    """
    if simulations < 1:
        raise ValueError(f"simulations must be >= 1, got {simulations}")
    root_node = _Node(root)
    for _ in range(simulations):
        if stop is not None and stop.is_set():
            raise SearchCancelled
        _simulate(gs, root_node, evaluate)

    lost = root_node.lost()
    return SearchResult(
        visits=root_node.visits,
        lost=lost,
        wdl=root_node.wdl_sums.sum(axis=0) / simulations,
        ranking=np.lexsort((-root_node.priors, -root_node.visits, lost)),
    )


def _simulate(
    gs: GameState, root: _Node, evaluate: Callable[[GameState], Evaluation]
) -> None:
    """Walk to a new or finished position and add its outcome to every move on the way."""
    path: list[tuple[_Node, int]] = []
    node = root
    try:
        while node.moves:
            choice = node.select()
            gs.makeMove(node.moves[choice])
            path.append((node, choice))
            child = node.children[choice]
            if child is None:
                node.children[choice] = node = _expand(gs, evaluate)
                break
            node = child
    finally:
        for _ in path:
            gs.undoMove()

    if node.wdl is _CHECKMATED and len(path) > 1:
        previous, choice = path[-2]  # The move that allowed this mate.
        previous.allows_mate[choice] = True

    wdl = node.wdl
    for parent, choice in reversed(path):
        wdl = wdl[::-1]  # One player's win is the other's loss.
        parent.visits[choice] += 1
        parent.wdl_sums[choice] += wdl

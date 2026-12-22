"""Background AI opponent for live games.

Every public method must be called from the main (Pygame) thread, which is the only
thread that touches the live ``GameState``. The worker thread receives the starting FEN and
the UCI moves played since, and returns a UCI string. Importing this module does not import
``torch``.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging as log
from pathlib import Path
import threading
import time

from src.ai.adapter import ChessAIAdapter, PolicyValuePredictor
from src.ai.model import TorchPolicyValuePredictor
from src.constants import Player
from src.game_engine import GameState
from src.moves import Move

DEFAULT_CHECKPOINT = Path("checkpoints/lichess-1000-1500/best.pt")
DEFAULT_TEMPERATURE = 0.5
DEFAULT_SIMULATIONS = 0


class CheckpointError(Exception):
    """The AI checkpoint cannot be used; the message is suitable for the start menu."""


@dataclass(frozen=True)
class _Job:
    future: Future[str]
    generation: int
    dispatched_at: float
    stop: threading.Event


def _play_uci(gs: GameState, uci: str) -> Move | None:
    """Play a legal move given in UCI notation, or return ``None`` if there is none."""
    for move in gs.get_all_possible_moves():
        if move.getChessNotation() == uci:
            gs.makeMove(move)
            return move
    return None


def _compute_uci(
    adapter: ChessAIAdapter, start_fen: str, moves: tuple[str, ...], stop: threading.Event
) -> str:
    """Worker-thread entry point: choose a move on a private replay of the game.

    The replay is needed because a FEN alone has no earlier positions to detect repetition.
    """
    gs = GameState.from_fen(start_fen)
    for uci in moves:
        if _play_uci(gs, uci) is None:
            raise ValueError(f"cannot replay move {uci}")
    return adapter.select_move(gs, stop=stop).uci


class AIGameController:
    """Runs AI turns on one worker thread and applies their results on the main thread."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        temperature: float = DEFAULT_TEMPERATURE,
        min_move_delay_sec: float = 0.3,
        load_predictor: Callable[
            [Path], PolicyValuePredictor
        ] = TorchPolicyValuePredictor.from_checkpoint,
        clock: Callable[[], float] = time.monotonic,
        simulations: int = DEFAULT_SIMULATIONS,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.temperature = temperature
        self.simulations = simulations
        self.min_move_delay_sec = min_move_delay_sec
        self.human_color: Player | None = None
        self.generation = 0
        self.error: str | None = None
        self._load_predictor = load_predictor
        self._clock = clock
        self._adapter: ChessAIAdapter | None = None
        self._job: _Job | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chess-ai")

    @property
    def is_loaded(self) -> bool:
        return self._adapter is not None

    @property
    def thinking(self) -> bool:
        """Whether a move for the current position is being computed or paced."""
        return self._job is not None and self._job.generation == self.generation

    def load(self) -> None:
        """Load the checkpoint once and reuse it for later games.

        Raises :class:`CheckpointError` if it is missing or unusable. Failures are not
        cached, so the player can put the file in place and try again.
        """
        if self._adapter is not None:
            return
        try:
            found = self.checkpoint_path.is_file()
        except OSError as exc:  # E.g. no access to the directory, or an overlong path.
            log.exception("Cannot access AI checkpoint %s", self.checkpoint_path)
            raise CheckpointError(
                f"AI checkpoint cannot be accessed ({exc.strerror}): {self.checkpoint_path}. "
                "Start the game with --checkpoint <path> to use another one."
            ) from exc
        if not found:
            raise CheckpointError(
                f"AI checkpoint not found: {self.checkpoint_path}. Train a model or start "
                "the game with --checkpoint <path>."
            )
        try:
            predictor = self._load_predictor(self.checkpoint_path)
        except Exception as exc:  # Corrupt files fail in many ways inside torch/pickle.
            log.exception("Failed to load AI checkpoint %s", self.checkpoint_path)
            raise CheckpointError(
                f"AI checkpoint is corrupt or incompatible: {self.checkpoint_path}. Start the "
                "game with --checkpoint <path> to use another one (details in app.log)."
            ) from exc
        self._adapter = ChessAIAdapter(
            predictor, temperature=self.temperature, simulations=self.simulations
        )

    def start_game(self, human_color: Player | None) -> None:
        """Begin a session; ``None`` means both sides are human. Call :meth:`load` first for AI."""
        if human_color is not None and self._adapter is None:
            raise RuntimeError("load() must succeed before starting a game against the AI")
        self.cancel()
        self.human_color = human_color

    def cancel(self) -> None:
        """Invalidate any AI move in flight and clear the last error."""
        self.generation += 1
        self.error = None
        if self._job is not None:
            self._job.future.cancel()  # Only stops a queued job; a running one goes stale.
            self._job.stop.set()  # Ends a running search early.

    def is_ai_turn(self, gs: GameState) -> bool:
        """Whether the AI side is to move, including when the game has just ended."""
        return self.human_color is not None and gs.whiteToMove != (
            self.human_color == Player.WHITE
        )

    def update(self, gs: GameState) -> Move | None:
        """Advance the AI turn without blocking; return the move if one was just played."""
        if self._job is not None and self._job.generation != self.generation:
            self._job = None
        if self.error or not self.is_ai_turn(gs) or gs.checkmate or gs.stalemate or gs.draw:
            return None

        if self._job is None:
            stop = threading.Event()
            moves = tuple(move.getChessNotation() for move in gs.moveLog)
            self._job = _Job(
                future=self._executor.submit(
                    _compute_uci, self._adapter, gs.startFen, moves, stop
                ),
                generation=self.generation,
                dispatched_at=self._clock(),
                stop=stop,
            )
            return None

        job = self._job
        if (
            not job.future.done()
            or self._clock() - job.dispatched_at < self.min_move_delay_sec
        ):
            return None

        self._job = None
        exc = job.future.exception()
        if exc is not None:
            return self._fail(f"{type(exc).__name__}: {exc}", exc)
        uci = job.future.result()
        return _play_uci(gs, uci) or self._fail(f"illegal move {uci}")

    def _fail(self, message: str, exc: BaseException | None = None) -> None:
        """Record an error; ``update`` stays idle until undo or a new game clears it."""
        log.error("AI move failed: %s", message, exc_info=exc)
        self.error = message

    def undo(self, gs: GameState) -> None:
        """Take back moves up to the human's previous decision (one ply without an AI)."""
        self.cancel()
        if self.human_color is None or self.is_ai_turn(gs):
            plies = 1
        else:
            # With a single ply logged, the AI opened as White and there is nothing to undo.
            plies = 2 if len(gs.moveLog) >= 2 else 0
        for _ in range(min(plies, len(gs.moveLog))):
            gs.undoMove()

    def shutdown(self) -> None:
        self.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

"""Color-balanced match arena, built-in and UCI opponents, and Elo estimation.

Offline only: depends on ``chess`` and MUST NOT be imported by gameplay.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass, replace
import io
import math
import multiprocessing
from multiprocessing.connection import Connection, wait
from pathlib import Path
import random
import shutil
import signal
import sys
import traceback
from typing import Any, Protocol

import chess
import chess.engine
import chess.pgn

from src.ai.adapter import ChessAIAdapter
from src.ai.model import TorchPolicyValuePredictor
from src.game_engine import GameState

# Ordered so that a short match still mixes 1. e4, 1. d4, 1. c4, and 1. Nf3 games.
OPENING_BOOK: tuple[tuple[str, ...], ...] = tuple(
    tuple(line.split())
    for line in (
        "e2e4 e7e5 g1f3 b8c6",  # Open Game
        "d2d4 d7d5 c2c4 e7e6",  # Queen's Gambit Declined
        "c2c4 e7e5 b1c3 g8f6",  # English, Reversed Sicilian
        "g1f3 d7d5 g2g3 g8f6",  # King's Indian Attack
        "e2e4 c7c5 g1f3 d7d6",  # Sicilian
        "d2d4 g8f6 c2c4 g7g6",  # King's Indian / Gruenfeld
        "e2e4 e7e6 d2d4 d7d5",  # French
        "d2d4 d7d5 c2c4 c7c6",  # Slav
        "c2c4 c7c5 g1f3 g8f6",  # Symmetrical English
        "e2e4 c7c6 d2d4 d7d5",  # Caro-Kann
        "d2d4 g8f6 c2c4 e7e6",  # Nimzo- / Queen's Indian
        "g1f3 g8f6 g2g3 g7g6",  # Double fianchetto Reti
        "e2e4 e7e5 g1f3 g8f6",  # Petroff
        "d2d4 d7d5 g1f3 g8f6",  # Queen's Pawn Game
        "e2e4 c7c5 g1f3 b8c6",  # Open Sicilian
        "c2c4 g8f6 b1c3 e7e6",  # English, Anglo-Indian
        "e2e4 e7e5 f1c4 g8f6",  # Bishop's Opening
        "d2d4 d7d5 c1f4 g8f6",  # London System
        "e2e4 c7c5 g1f3 e7e6",  # Sicilian, ...e6
        "g1f3 d7d5 c2c4 e7e6",  # Reti
        "d2d4 d7d5 c2c4 d5c4",  # Queen's Gambit Accepted
        "e2e4 d7d6 d2d4 g8f6",  # Pirc
        "c2c4 e7e5 g2g3 g8f6",  # English, Bremen
        "e2e4 e7e5 b1c3 g8f6",  # Vienna
        "d2d4 g8f6 g1f3 g7g6",  # Indian Game
    )
)

DEFAULT_MAX_PLIES: int = 300
PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
_Z95 = 1.959964


class ArenaError(RuntimeError):
    """A match cannot continue: illegal move, engine failure, or disagreeing boards."""


class EngineUnavailableError(RuntimeError):
    """The requested UCI engine is missing or cannot be started as configured."""


# --- Players -----------------------------------------------------------------------------


class ArenaOpponent(Protocol):
    """A player. Both sides of a match use this interface, including the evaluated model."""

    name: str

    def choose_uci_move(self, gs: GameState, board: chess.Board, rng: random.Random) -> str:
        """Return a legal move in UCI notation without modifying ``gs`` or ``board``."""
        ...

    def new_game(self) -> None:
        """Called before each game."""

    def close(self) -> None:
        """Release external resources. Safe to call more than once."""


class RandomOpponent(ArenaOpponent):
    """Plays a uniformly random legal move."""

    name = "random"

    def choose_uci_move(self, gs: GameState, board: chess.Board, rng: random.Random) -> str:
        return rng.choice([move.uci() for move in board.legal_moves])


class GreedyMaterialOpponent(ArenaOpponent):
    """Maximizes immediate material gain (captures and promotions), ties broken at random."""

    name = "greedy-material"

    def choose_uci_move(self, gs: GameState, board: chess.Board, rng: random.Random) -> str:
        gains = {move.uci(): _material_gain(board, move) for move in board.legal_moves}
        best = max(gains.values())
        return rng.choice([uci for uci, gain in gains.items() if gain == best])


def _material_gain(board: chess.Board, move: chess.Move) -> int:
    gain = 0
    if board.is_en_passant(move):
        gain += PIECE_VALUES[chess.PAWN]
    elif captured := board.piece_type_at(move.to_square):
        # Castling is encoded as a king move to an empty square, so this is a capture.
        gain += PIECE_VALUES[captured]
    if move.promotion:
        gain += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]
    return gain


class CheckpointOpponent(ArenaOpponent):
    """Plays through the runtime :class:`ChessAIAdapter`."""

    def __init__(self, adapter: ChessAIAdapter, name: str) -> None:
        self.adapter = adapter
        self.name = name

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        temperature: float = 0.5,
        top_p: float = 0.95,
        simulations: int = 0,
    ) -> CheckpointOpponent:
        # Single positions run faster on the CPU than on mps, and repeatably.
        predictor = TorchPolicyValuePredictor.from_checkpoint(path)
        adapter = ChessAIAdapter(
            predictor, temperature=temperature, top_p=top_p, simulations=simulations
        )
        search = f", {simulations} simulations" if simulations else ""
        return cls(adapter, name=f"{Path(path).stem} (T={temperature:g}{search})")

    def choose_uci_move(self, gs: GameState, board: chess.Board, rng: random.Random) -> str:
        return self.adapter.select_move(gs, rng=rng).uci


class UCIEngineOpponent(ArenaOpponent):
    """An external UCI engine such as Stockfish, optionally limited to ``elo``.

    Thinks for ``move_time`` seconds per move, or for ``nodes`` nodes when given.
    """

    def __init__(
        self,
        binary: str = "stockfish",
        elo: int | None = None,
        nodes: int | None = None,
        move_time: float = 0.05,
    ) -> None:
        if nodes is not None and nodes < 1:
            raise ValueError(f"nodes must be >= 1, got {nodes}")
        if not (math.isfinite(move_time) and move_time > 0):
            raise ValueError(f"move_time must be finite and > 0, got {move_time}")
        path = shutil.which(binary)
        if path is None:
            raise EngineUnavailableError(f"UCI engine not found or not executable: {binary!r}")

        self._limit = chess.engine.Limit(time=None if nodes else move_time, nodes=nodes)
        self._game: object = object()
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(path)
        except (OSError, TimeoutError, chess.engine.EngineError) as exc:
            raise EngineUnavailableError(f"Could not start UCI engine {path}: {exc!r}") from exc
        try:
            if elo is not None:
                self._engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        except (TimeoutError, chess.engine.EngineError) as exc:
            self.close()
            raise EngineUnavailableError(f"{path} cannot play at Elo {elo}: {exc}") from exc
        except BaseException:
            self.close()
            raise
        self.name = self._engine.id.get("name", Path(path).name)
        if elo is not None:
            self.name += f" (Elo {elo})"

    def new_game(self) -> None:
        self._game = object()

    def choose_uci_move(self, gs: GameState, board: chess.Board, rng: random.Random) -> str:
        try:
            move = self._engine.play(board, self._limit, game=self._game).move
        except (TimeoutError, chess.engine.EngineError) as exc:
            moves = " ".join(played.uci() for played in board.move_stack)
            raise ArenaError(
                f"{self.name} failed: {exc!r}\n  FEN: {board.fen()}\n  moves: {moves}"
            ) from exc
        if move is None:
            raise ArenaError(f"{self.name} returned no move in {board.fen()}")
        return move.uci()

    def close(self) -> None:
        try:
            self._engine.quit()
        except (TimeoutError, chess.engine.EngineError):
            pass  # Already dead or unresponsive; close() below kills the process.
        finally:
            self._engine.close()


# --- Matches -----------------------------------------------------------------------------


@dataclass(frozen=True)
class GameRecord:
    """One finished game. ``model_score`` is 1, 0.5, or 0 for the evaluated model."""

    model_is_white: bool
    opening: tuple[str, ...]
    moves: tuple[str, ...]
    result: str
    termination: str
    model_score: float
    pgn: chess.pgn.Game


class _SyncedGame:
    """The authoritative :class:`GameState` and a ``chess.Board`` that must always match it."""

    def __init__(self) -> None:
        self.gs = GameState()
        self.board = chess.Board()
        self.moves: list[str] = []
        self._refresh()

    def push(self, uci: str, player: str) -> None:
        move = self._legal.get(uci)
        if move is None:
            raise self._error(f"{player} played illegal move {uci!r}")
        self.gs.makeMove(move)
        self.board.push_uci(uci)
        self.moves.append(uci)
        self._refresh()

    def termination(self) -> str | None:
        return "checkmate" if self.gs.checkmate else self.gs.drawReason

    def _refresh(self) -> None:
        self._legal = {m.getChessNotation(): m for m in self.gs.get_all_possible_moves()}
        for what, ours, reference in (
            ("position", self.gs.to_fen(), self.board.fen(en_passant="fen")),
            ("legal moves", sorted(self._legal), sorted(m.uci() for m in self.board.legal_moves)),
            ("termination", self.termination(), _board_termination(self.board)),
        ):
            if ours != reference:
                raise self._error(
                    f"GameState and chess.Board disagree on {what}: {ours} != {reference}"
                )

    def _error(self, message: str) -> ArenaError:
        moves = " ".join(self.moves) or "none"
        return ArenaError(f"{message}\n  FEN: {self.gs.to_fen()}\n  moves: {moves}")


def _board_termination(board: chess.Board) -> str | None:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient-material"
    if board.is_fifty_moves():
        return "fifty-move-rule"
    if board.is_repetition(3):
        return "threefold-repetition"
    return None


def play_game(
    model: ArenaOpponent,
    opponent: ArenaOpponent,
    model_is_white: bool,
    opening: Sequence[str] = (),
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int | str = 0,
) -> GameRecord:
    """Play one game to a terminal position, or adjudicate a draw after ``max_plies``."""
    if max_plies <= len(opening):
        raise ValueError(f"max_plies must exceed the {len(opening)}-ply opening")
    white, black = (model, opponent) if model_is_white else (opponent, model)
    # Separate streams, so one player's draws never shift the other's choices.
    rngs = {side: random.Random(f"{seed}/{side}") for side in ("model", "opponent")}
    model.new_game()
    opponent.new_game()

    game = _SyncedGame()
    for uci in opening:
        game.push(uci, "opening book")
    while (termination := game.termination()) is None and len(game.moves) < max_plies:
        model_to_move = game.gs.whiteToMove == model_is_white
        player = model if model_to_move else opponent
        rng = rngs["model" if model_to_move else "opponent"]
        game.push(player.choose_uci_move(game.gs, game.board, rng), player.name)

    if termination == "checkmate":
        result = "0-1" if game.gs.whiteToMove else "1-0"
        model_score = 1.0 if (result == "1-0") == model_is_white else 0.0
    else:
        result, model_score = "1/2-1/2", 0.5
    termination = termination or "ply-cap"

    pgn = chess.pgn.Game.from_board(game.board)
    pgn.headers["White"], pgn.headers["Black"] = white.name, black.name
    pgn.headers["Result"] = result
    pgn.headers["Termination"] = "adjudication" if termination == "ply-cap" else "normal"
    pgn.end().comments = [termination]
    return GameRecord(
        model_is_white=model_is_white,
        opening=tuple(opening),
        moves=tuple(game.moves),
        result=result,
        termination=termination,
        model_score=model_score,
        pgn=pgn,
    )


def _check_match(num_games: int, openings: Sequence[Sequence[str]]) -> None:
    if num_games < 2 or num_games % 2:
        raise ValueError(f"num_games must be a positive even number, got {num_games}")
    if not openings:
        raise ValueError("openings must not be empty")


def _play_match_game(
    model: ArenaOpponent,
    opponent: ArenaOpponent,
    index: int,
    max_plies: int,
    seed: int,
    openings: Sequence[Sequence[str]],
) -> GameRecord:
    """Play game ``index`` of a match, which does not depend on the games before it."""
    record = play_game(
        model,
        opponent,
        model_is_white=index % 2 == 0,
        opening=openings[(index // 2) % len(openings)],
        max_plies=max_plies,
        seed=f"{seed}/{index}",
    )
    record.pgn.headers["Event"] = "Offline model evaluation"
    record.pgn.headers["Round"] = str(index + 1)
    return record


def play_match(
    model: ArenaOpponent,
    opponent: ArenaOpponent,
    num_games: int = 2 * len(OPENING_BOOK),
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = 42,
    openings: Sequence[Sequence[str]] = OPENING_BOOK,
    on_game: Callable[[int, GameRecord], None] | None = None,
) -> list[GameRecord]:
    """Play each opening twice with colors swapped, cycling through ``openings``.

    The same seed replays the same games, except against UCI engines, which are not seeded.
    ``on_game`` is called with the index and record of each finished game.
    """
    _check_match(num_games, openings)
    records = []
    for index in range(num_games):
        record = _play_match_game(model, opponent, index, max_plies, seed, openings)
        records.append(record)
        if on_game:
            on_game(index, record)
    return records


def play_parallel_match(
    build_players: Callable[[], tuple[ArenaOpponent, ArenaOpponent]],
    workers: int,
    num_games: int = 2 * len(OPENING_BOOK),
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = 42,
    openings: Sequence[Sequence[str]] = OPENING_BOOK,
    on_game: Callable[[int, GameRecord], None] | None = None,
) -> list[GameRecord]:
    """Play the same match as :func:`play_match` in ``workers`` spawned processes.

    ``build_players`` must be picklable. Each worker calls it once for its own
    ``(model, opponent)``. ``on_game`` is called in the order that games finish.
    """
    _check_match(num_games, openings)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    context = multiprocessing.get_context("spawn")
    processes: list[multiprocessing.process.BaseProcess] = []
    connections: list[Connection] = []
    records: dict[int, GameRecord] = {}
    waiting = iter(range(num_games))
    playing: dict[Connection, int] = {}
    failure: Exception | None = None
    try:
        for _ in range(min(workers, num_games)):
            ours, theirs = context.Pipe()
            connections.append(ours)
            process = context.Process(
                target=_run_worker, args=(theirs, build_players, max_plies, seed, openings)
            )
            process.start()
            processes.append(process)
            theirs.close()  # Leaves the worker as the only holder, so its death is noticed.
            playing[ours] = next(waiting)
            ours.send(playing[ours])

        while playing and failure is None:
            # Take every finished game of this round, even if another worker has failed.
            for connection in wait(list(playing)):
                index = playing.pop(connection)
                try:
                    outcome = connection.recv()
                except (EOFError, OSError):
                    outcome = ArenaError(f"A match worker died during game {index + 1}")
                if isinstance(outcome, Exception):
                    failure = failure or outcome
                    continue
                pgn = chess.pgn.read_game(io.StringIO(outcome.pgn))
                records[index] = replace(outcome, pgn=pgn)
                if on_game:
                    on_game(index, records[index])
                if (following := next(waiting, None)) is not None:
                    playing[connection] = following
                    with suppress(OSError):  # A dead worker is reported by recv() above.
                        connection.send(following)
        if failure is not None:
            raise failure
    finally:
        for connection in connections:
            connection.close()  # Tells idle workers to exit.
        if len(records) < num_games:
            for process in processes:
                process.terminate()
        for process in processes:
            process.join(timeout=20)
            if process.is_alive():
                process.kill()
                process.join()
    return [records[index] for index in range(num_games)]


def _run_worker(
    connection: Connection,
    build_players: Callable[[], tuple[ArenaOpponent, ArenaOpponent]],
    max_plies: int,
    seed: int,
    openings: Sequence[Sequence[str]],
) -> None:
    """Worker process: play the requested games until the parent closes ``connection``."""
    import torch

    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # On Ctrl+C the parent stops the workers.

    playing = stopping = False

    def stop(*_: object) -> None:
        # Raising while the players are being created or closed could leave an engine running.
        nonlocal stopping
        stopping = True
        if playing:
            sys.exit(1)

    signal.signal(signal.SIGTERM, stop)
    failure: Exception | None = None
    try:
        model, opponent = build_players()
        with closing(model), closing(opponent):
            try:
                playing = True
                while not stopping:
                    index = connection.recv()
                    record = _play_match_game(model, opponent, index, max_plies, seed, openings)
                    # As text, because a long game tree is too deeply nested to pickle.
                    connection.send(replace(record, pgn=str(record.pgn)))
            finally:
                playing = False
    except (EOFError, ConnectionError):
        return  # The parent is done, or gone.
    except (ArenaError, EngineUnavailableError) as exc:
        failure = exc
    except Exception:
        failure = ArenaError(f"A match worker failed:\n{traceback.format_exc()}")
    if failure is not None:
        with suppress(ConnectionError):  # The parent stops listening after the first failure.
            connection.send(failure)


def write_pgn(records: Sequence[GameRecord], path: str | Path) -> None:
    """Write one PGN game per record."""
    Path(path).write_text("".join(f"{record.pgn}\n\n" for record in records), encoding="utf-8")


# --- Elo ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class EloEstimate:
    """Elo difference with its 95% interval.

    ``capped`` marks interval ends that hit the largest score ``N`` games can resolve: the
    true value may lie beyond them.
    """

    diff: float
    low: float
    high: float
    capped: tuple[bool, bool]


def score_to_elo(score: float) -> float:
    """Logistic Elo difference for an expected score strictly between 0 and 1."""
    return 400.0 * math.log10(score / (1.0 - score))


def estimate_elo(wins: int, draws: int, losses: int) -> EloEstimate:
    """Elo difference and 95% interval from a win/draw/loss tally.

    The interval is Wilson's, which assumes the largest variance the score allows. A sample
    standard error would be undefined for one game, zero for a sweep, and too small near one.
    """
    if min(wins, draws, losses) < 0:
        raise ValueError("wins, draws, and losses must be >= 0")
    n = wins + draws + losses
    if n == 0:
        raise ValueError("Cannot estimate Elo from zero games")

    mean = (wins + 0.5 * draws) / n
    z2 = _Z95**2
    center = (mean + z2 / (2 * n)) / (1 + z2 / n)
    margin = _Z95 * math.sqrt(mean * (1 - mean) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    floor, ceiling = 0.5 / (n + 1), (n + 0.5) / (n + 1)
    low, high = center - margin, center + margin
    return EloEstimate(
        diff=score_to_elo(min(max(mean, floor), ceiling)),
        low=score_to_elo(max(low, floor)),
        high=score_to_elo(min(high, ceiling)),
        capped=(low < floor, high > ceiling),
    )


def summarize_match(
    records: Sequence[GameRecord], opponent_elo: float | None = None
) -> dict[str, Any]:
    """JSON-ready match summary, with an absolute rating when ``opponent_elo`` is known."""
    scores = [record.model_score for record in records]
    wins, draws, losses = (scores.count(value) for value in (1.0, 0.5, 0.0))
    elo = estimate_elo(wins, draws, losses)
    terminations: dict[str, int] = {}
    for record in records:
        terminations[record.termination] = terminations.get(record.termination, 0) + 1
    if opponent_elo is None:
        rating = rating_ci = None
    else:
        rating = opponent_elo + elo.diff
        rating_ci = [opponent_elo + elo.low, opponent_elo + elo.high]
    return {
        "games": len(records),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": 100.0 * sum(scores) / len(records),
        "elo_diff": elo.diff,
        "elo_ci_95": [elo.low, elo.high],
        "elo_ci_95_capped": list(elo.capped),
        "opponent_elo": opponent_elo,
        "model_elo": rating,
        "model_elo_ci_95": rating_ci,
        "distinct_games": len({record.moves for record in records}),
        "total_plies": sum(len(record.moves) for record in records),
        "terminations": terminations,
    }

"""Synthetic Lichess-style PGN archives for the offline pipeline tests."""
from __future__ import annotations

from pathlib import Path
import random

import chess
import chess.pgn
import zstandard

from src.ai.dataset import assign_game_split


def game_url(name: str) -> str:
    return f"https://lichess.org/{name}"


def urls_for_split(split: str, count: int) -> list[str]:
    """First ``count`` synthetic game URLs that hash into ``split``."""
    urls = (game_url(f"game{i:04d}") for i in range(10_000))
    return [url for url in urls if assign_game_split(url) == split][:count]


def make_game(
    site: str = "https://lichess.org/abcd1234",
    plies: int = 20,
    seed: int = 0,
    clocks: list[float] | None = None,
    **headers: str,
) -> str:
    """Render a random legal game; ``headers`` override the eligible defaults."""
    tags = {
        "Event": "Rated Rapid game",
        "Site": site,
        "White": "alice",
        "Black": "bob",
        "Result": "1-0",
        "WhiteElo": "1250",
        "BlackElo": "1310",
        "TimeControl": "600+0",
        "Termination": "Normal",
        **headers,
    }
    rng = random.Random(seed)
    game = chess.pgn.Game()
    game.headers["Result"] = tags["Result"]
    node: chess.pgn.GameNode = game
    for ply in range(plies):
        board = node.board()
        # Skip moves that end the game so every fixture reaches the requested length.
        moves = [m for m in board.legal_moves if not _ends_game(board, m)]
        node = node.add_variation(rng.choice(moves))
        if clocks is not None:
            node.set_clock(clocks[ply])
    # Tags are written by hand: python-chess refuses to export an unknown Variant.
    tag_lines = "".join(f'[{name} "{value}"]\n' for name, value in tags.items())
    movetext = game.accept(chess.pgn.StringExporter(headers=False, columns=None))
    return f"{tag_lines}\n{movetext}\n\n"


def _ends_game(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    ended = not any(board.legal_moves)
    board.pop()
    return ended


def write_archive(path: Path, games: list[str], frames: int = 1) -> Path:
    """Write ``games`` as ``.pgn`` or, by suffix, ``.pgn.zst`` made of ``frames`` frames."""
    data = "".join(games).encode()
    if path.suffix == ".zst":
        size = -(-len(data) // frames)
        chunks = [data[i : i + size] for i in range(0, len(data), size)]
        data = b"".join(zstandard.ZstdCompressor().compress(chunk) for chunk in chunks)
    path.write_bytes(data)
    return path

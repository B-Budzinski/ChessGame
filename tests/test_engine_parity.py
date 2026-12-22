"""Parity verification between the custom GameState engine and python-chess.

Draw semantics: GameState applies 50-move and threefold-repetition draws
automatically once they have *occurred* (halfmove clock >= 100, position seen
3 times). python-chess's ``can_claim_draw()`` additionally reports draws that
would only arise after the *next* move, so we compare against the occurred
conditions (``is_fifty_moves()`` / ``is_repetition(3)``) that ``claim_draw=True``
is built from.
"""
import random

import chess
import pytest

from src.game_engine import GameState

CURATED_FENS = [
    # Standard perft suite
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  # Kiwipete
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    # En-passant pins and checking-pawn captures
    "8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - c6 0 2",
    "8/8/8/8/Q2pP2k/8/8/4K3 b - e3 0 1",
    "8/8/8/3k4/1pP5/8/8/4K3 b - c3 0 1",
    # Castling edge cases
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "4k3/3r1r2/8/8/8/8/8/R3K2R w KQ - 0 1",
    "4k3/8/8/8/8/8/8/RN2K2R w KQ - 0 1",
    "4r2k/8/8/8/8/8/8/R3K2R w KQ - 0 1",
    "4k3/1r6/8/8/8/8/8/R3K2R w KQ - 0 1",
    "4k3/6r1/8/8/8/8/8/R3K2R w KQ - 0 1",
    # Promotions
    "3n1b1k/4P3/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/1p4p1/R3K2R b KQ - 0 1",
    # Double checks
    "4k3/8/8/b7/8/8/8/4K2r w - - 0 1",
    "4k3/8/8/8/8/3n4/8/4K2r w - - 0 1",
    # Checkmate / stalemate
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "k7/8/1QK5/8/8/8/8/8 b - - 0 1",
    # Insufficient material (and near-misses)
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/5N2/8/4K3 w - - 0 1",
    "4k3/2b5/8/8/8/2B5/8/4K3 w - - 0 1",
    "4k3/3b4/8/8/8/2B5/8/4K3 w - - 0 1",
    "4k3/3n4/8/8/8/5N2/8/4K3 w - - 0 1",
    # Fifty-move boundary
    "7k/8/8/8/8/8/8/R3K3 w - - 99 60",
    "7k/8/8/8/8/8/8/R3K3 w - - 100 60",
]


def legal_ucis(gs: GameState) -> set[str]:
    return {m.getChessNotation() for m in gs.get_all_possible_moves()}


def reference_status(board: chess.Board) -> dict:
    draw = (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_repetition(3)
    )
    return {
        "in_check": board.is_check(),
        "checkmate": board.is_checkmate(),
        "stalemate": board.is_stalemate(),
        "draw": draw,
    }


def engine_status(gs: GameState) -> dict:
    return {
        "in_check": gs.in_check,
        "checkmate": gs.checkmate,
        "stalemate": gs.stalemate,
        "draw": gs.draw,
    }


def assert_parity(gs: GameState, board: chess.Board, context: str) -> None:
    ours = legal_ucis(gs)
    ref = {m.uci() for m in board.legal_moves}
    assert ours == ref, (
        f"{context}: legal move mismatch at {board.fen()}\n"
        f"  missing: {sorted(ref - ours)}\n  extra: {sorted(ours - ref)}"
    )
    assert gs.to_fen() == board.fen(en_passant="fen"), f"{context}: FEN mismatch"
    assert engine_status(gs) == reference_status(board), (
        f"{context}: status mismatch at {board.fen()}: "
        f"{engine_status(gs)} vs {reference_status(board)}"
    )


def play(gs: GameState, uci: str) -> None:
    move = next(m for m in gs.get_all_possible_moves() if m.getChessNotation() == uci)
    gs.makeMove(move)


@pytest.mark.parametrize("fen", CURATED_FENS)
def test_curated_fen_parity(fen: str):
    assert_parity(GameState.from_fen(fen), chess.Board(fen), f"curated {fen}")


def _snapshot(gs: GameState) -> tuple:
    return (gs.to_fen(), legal_ucis(gs), engine_status(gs), dict(gs.positionCounts))


NUM_GAMES = 100
MAX_PLIES = 160
UNDO_EVERY = 25
UNDO_DEPTH = 4


@pytest.mark.parametrize("seed", range(NUM_GAMES))
def test_seeded_random_game_parity(seed: int):
    rng = random.Random(seed)
    gs = GameState()
    board = chess.Board()
    assert_parity(gs, board, f"seed {seed} ply 0")

    for ply in range(1, MAX_PLIES + 1):
        if board.is_checkmate() or gs.draw or board.is_game_over():
            break

        # Periodic multi-ply rollback check
        if ply % UNDO_EVERY == 0:
            snapshots = []
            for _ in range(UNDO_DEPTH):
                legal = sorted(m.uci() for m in board.legal_moves)
                if not legal or gs.checkmate or gs.draw:
                    break
                snapshots.append(_snapshot(gs))
                uci = rng.choice(legal)
                play(gs, uci)
                board.push_uci(uci)
            while snapshots:
                gs.undoMove()
                board.pop()
                assert _snapshot(gs) == snapshots.pop(), f"seed {seed} ply {ply}: undo mismatch"
                assert_parity(gs, board, f"seed {seed} ply {ply} after undo")

        uci = rng.choice(sorted(m.uci() for m in board.legal_moves))
        play(gs, uci)
        board.push_uci(uci)
        assert_parity(gs, board, f"seed {seed} ply {ply} ({uci})")

    reference_over = board.is_checkmate() or reference_status(board)["draw"]
    assert (gs.checkmate or gs.draw) == reference_over

import pytest
from src.constants import Square
from src.game_engine import GameState


ROUND_TRIP_FENS = [
    # Starting position
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    # Midgame (Kiwipete / asymmetric castling & clocks)
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b KQk - 4 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 7 12",
    # En-passant positions (White and Black target squares)
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPP2PPP/RNBQKBNR b KQkq e3 0 3",
    # Promotion-ready positions
    "4k3/P7/8/8/8/8/7p/4K3 w - - 2 40",
    "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R b KQkq - 15 31",
]


def test_default_gamestate_exports_starting_fen():
    gs = GameState()
    assert gs.to_fen() == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.mark.parametrize("fen", ROUND_TRIP_FENS)
def test_fen_round_trip(fen: str):
    gs = GameState.from_fen(fen)
    assert gs.to_fen() == fen


def test_from_fen_populates_fields_accurately():
    fen = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w Kq f6 9 14"
    gs = GameState.from_fen(fen)

    assert gs.whiteToMove is True
    assert gs.enPassantPossible == (2, 5)  # f6 -> row 2, col 5
    assert gs.halfmoveClock == 9
    assert gs.fullmoveNumber == 14
    assert gs.board[3][4] == Square.wp  # e5
    assert gs.board[3][5] == Square.bp  # f5
    assert gs.to_fen() == fen


@pytest.mark.parametrize(
    "bad_fen",
    [
        "",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",  # 7 ranks
        "8/8/8/8/8/8/8/7 w - - 0 1",  # short rank
        "8/8/8/8/8/8/8/4X3 w - - 0 1",  # invalid piece
        "8/8/8/8/8/8/8/4K2k x - - 0 1",  # invalid color
        "8/8/8/8/8/8/8/4K2k w Kx - 0 1",  # invalid castling
        "8/8/8/8/8/8/8/4K2k w - z9 0 1",  # invalid ep
        "8/8/8/8/8/8/8/4K2k w - - -1 1",  # negative halfmove
        "8/8/8/8/8/8/8/4K2k w - - 0 0",  # zero fullmove
    ],
)
def test_from_fen_rejects_invalid_strings(bad_fen: str):
    with pytest.raises(ValueError):
        GameState.from_fen(bad_fen)

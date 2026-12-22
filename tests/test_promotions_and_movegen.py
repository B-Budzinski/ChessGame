import logging
from src.constants import Square
from src.game_engine import GameState
from src.moves import Move


def test_non_promotion_uci_notation_remains_four_chars():
    gs = GameState()
    e2_e4 = Move((6, 4), (4, 4), gs)
    assert e2_e4.isPawnPromotion is False
    assert e2_e4.getChessNotation() == "e2e4"

    g1_f3 = Move((7, 6), (5, 5), gs)
    assert g1_f3.getChessNotation() == "g1f3"


def test_promotion_uci_notation_emits_five_chars_for_all_pieces():
    gs_white = GameState.from_fen("4k3/4P3/8/8/8/8/8/4K3 w - - 0 1")
    expected_white = [
        (Square.wQ, "e7e8q"),
        (Square.wR, "e7e8r"),
        (Square.wB, "e7e8b"),
        (Square.wN, "e7e8n"),
    ]
    for piece, uci in expected_white:
        move = Move((1, 4), (0, 4), gs_white, promotedPiece=piece)
        assert move.isPawnPromotion is True
        assert move.getChessNotation() == uci

    default_move = Move((1, 4), (0, 4), gs_white)
    assert default_move.isPawnPromotion is True
    assert default_move.getChessNotation() == "e7e8q"

    gs_black = GameState.from_fen("4k3/8/8/8/8/8/3p4/2R1K3 b - - 0 1")
    expected_black = [
        (Square.bQ, "d2c1q"),
        (Square.bR, "d2c1r"),
        (Square.bB, "d2c1b"),
        (Square.bN, "d2c1n"),
    ]
    for piece, uci in expected_black:
        move = Move((6, 3), (7, 2), gs_black, promotedPiece=piece)
        assert move.isPawnPromotion is True
        assert move.getChessNotation() == uci


def test_get_all_possible_moves_emits_four_promotions_per_target():
    # White pawn on e7 can push to e8 (4 promos) and capture d8/f8 (4 promos each) = 12 pawn moves + 5 king moves = 17
    gs = GameState.from_fen("3n1b1k/4P3/8/8/8/8/8/4K3 w - - 0 1")
    uci_moves = [m.getChessNotation() for m in gs.get_all_possible_moves()]
    pawn_ucis = [u for u in uci_moves if u.startswith("e7")]

    assert pawn_ucis == [
        "e7e8q", "e7e8r", "e7e8b", "e7e8n",
        "e7d8q", "e7d8r", "e7d8b", "e7d8n",
        "e7f8q", "e7f8r", "e7f8b", "e7f8n",
    ]
    assert len(uci_moves) == 17


def test_candidate_generation_move_counts_starting_and_kiwipete(caplog):
    with caplog.at_level(logging.DEBUG):
        start_gs = GameState()
        start_moves = start_gs.get_all_possible_moves()
        assert len(start_moves) == 20

        kiwipete_gs = GameState.from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        )
        kiwipete_moves = kiwipete_gs.get_all_possible_moves()
        assert len(kiwipete_moves) == 48

    # Confirm hot-path per-square debug spam was eliminated
    debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(debug_records) == 0


def test_two_click_human_promotion_flow_and_defensive_queen_fallback():
    # Two-click UI flow: create Move without promotedPiece -> validate -> assign promotedPiece -> makeMove
    gs = GameState.from_fen("7k/4P3/8/8/8/8/8/4K3 w - - 0 1")
    ui_move = Move((1, 4), (0, 4), gs)
    assert ui_move.promotedPiece is None
    gs.checkMoveValidity(ui_move)
    assert ui_move.valid is True
    assert ui_move.isPawnPromotion is True

    # Simulate user picking Knight in promotion dialog
    ui_move.promotedPiece = Square.wN
    gs.makeMove(ui_move)
    assert gs.board[0][4] == Square.wN

    gs.undoMove()
    assert gs.board[1][4] == Square.wp
    assert gs.board[0][4] == Square.EMPTY

    # Defensive Queen fallback when makeMove() is called with promotedPiece still None
    fallback_move = Move((1, 4), (0, 4), gs)
    gs.checkMoveValidity(fallback_move)
    assert fallback_move.valid is True
    assert fallback_move.promotedPiece is None
    gs.makeMove(fallback_move)
    assert fallback_move.promotedPiece == Square.wQ
    assert gs.board[0][4] == Square.wQ

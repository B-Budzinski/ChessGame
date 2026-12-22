from src.game_engine import GameState
from src.moves import Move


def test_pawn_does_not_attack_squares_directly_in_front():
    # White pawn on e2 (6, 4), Black pawn on d7 (1, 3)
    gs = GameState.from_fen("7k/3p4/8/8/8/8/4P3/K7 b - - 0 1")

    # Squares directly ahead of White pawn on e2: e3 (5, 4) and e4 (4, 4)
    assert gs.is_square_under_attack(5, 4, by_white=True) is False
    assert gs.is_square_under_attack(4, 4, by_white=True) is False

    # Squares directly ahead of Black pawn on d7: d6 (2, 3) and d5 (3, 3)
    assert gs.is_square_under_attack(2, 3, by_white=False) is False
    assert gs.is_square_under_attack(3, 3, by_white=False) is False

    # Opponent king may legally step onto the empty square directly in front of a pawn
    gs_king_step = GameState.from_fen("8/8/8/8/4k3/8/4P3/K7 b - - 0 1")
    king_move = Move((4, 4), (5, 4), gs_king_step)  # e4 -> e3 directly in front of e2 pawn
    gs_king_step.checkMoveValidity(king_move)
    assert king_move.valid is True


def test_pawn_attacks_empty_capture_diagonals():
    gs = GameState.from_fen("7k/3p4/8/8/8/8/4P3/K7 w - - 0 1")

    # White pawn on e2 (6, 4) attacks empty d3 (5, 3) and f3 (5, 5)
    assert gs.is_square_under_attack(5, 3, by_white=True) is True
    assert gs.is_square_under_attack(5, 5, by_white=True) is True

    # Black pawn on d7 (1, 3) attacks empty c6 (2, 2) and e6 (2, 4)
    assert gs.is_square_under_attack(2, 2, by_white=False) is True
    assert gs.is_square_under_attack(2, 4, by_white=False) is True

    # Black king on e4 cannot move onto empty d3 attacked by White pawn on e2
    gs_king_blocked = GameState.from_fen("8/8/8/8/4k3/8/4P3/K7 b - - 0 1")
    bad_king_move = Move((4, 4), (5, 3), gs_king_blocked)  # e4 -> d3
    gs_king_blocked.checkMoveValidity(bad_king_move)
    assert bad_king_move.valid is False


def test_king_does_not_attack_two_square_castling_offsets():
    # Unmoved White king on e1 with castling rights + h1/a1 rooks
    gs = GameState.from_fen("4k3/8/8/8/8/8/8/R3K2R b KQ - 0 1")

    # White king attacks 1-step neighbors d1 (7, 3), f1 (7, 5), e2 (6, 4)
    assert gs.is_square_under_attack(7, 3, by_white=True) is True
    assert gs.is_square_under_attack(7, 5, by_white=True) is True
    assert gs.is_square_under_attack(6, 4, by_white=True) is True

    # c1 (7, 2) and g1 (7, 6) are NOT attacked by the king (note: rooks on a1/h1 attack rank 1;
    # test without rooks to isolate king 2-square castling offset)
    gs_king_only = GameState.from_fen("4k3/8/8/8/8/8/8/4K3 b KQ - 0 1")
    assert gs_king_only.is_square_under_attack(7, 2, by_white=True) is False
    assert gs_king_only.is_square_under_attack(7, 6, by_white=True) is False


def test_ray_and_knight_attack_detection_with_blockers():
    gs = GameState.from_fen("4k3/8/3n4/8/1b2P3/8/4Q3/R3K3 w - - 0 1")

    # Black knight on d6 (2, 3) attacks c4 (4, 2) and e4 (4, 4)
    assert gs.is_square_under_attack(4, 2, by_white=False) is True
    assert gs.is_square_under_attack(4, 4, by_white=False) is True

    # Black bishop on b4 (4, 1) attacks d2 (6, 3), which is blocked from reaching e1 (7, 4) if d2 had a piece;
    # here d2 is empty so b4 bishop attacks e1!
    assert gs.is_square_under_attack(7, 4, by_white=False) is True

    # White queen on e2 (6, 4) is blocked northward along e-file by own pawn on e4 (4, 4)
    assert gs.is_square_under_attack(3, 4, by_white=True) is False  # e5 blocked
    assert gs.is_square_under_attack(5, 4, by_white=True) is True   # e3 open


def test_en_passant_exposing_horizontal_rook_or_queen_pin_is_illegal():
    # White king on a5, White pawn on b5, Black pawn on c5 (just moved c7-c5), Black rook on h5
    gs_white = GameState.from_fen("8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - c6 0 2")
    ep_move = Move((3, 1), (2, 2), gs_white)  # b5xc6 e.p.
    gs_white.checkMoveValidity(ep_move)
    assert ep_move.isEnPassant is True
    assert ep_move.valid is False

    # Black king on h4, Black pawn on d4, White pawn on e4 (just moved e2-e4), White queen on a4
    gs_black = GameState.from_fen("8/8/8/8/Q2pP2k/8/8/4K3 b - e3 0 1")
    ep_move_black = Move((4, 3), (5, 4), gs_black)  # d4xe3 e.p.
    gs_black.checkMoveValidity(ep_move_black)
    assert ep_move_black.isEnPassant is True
    assert ep_move_black.valid is False


def test_en_passant_capturing_checking_pawn_is_legal():
    # White pawn double-pushed c2-c4, giving check to Black king on d5; Black pawn on b4 can capture e.p. on c3
    gs = GameState.from_fen("8/8/8/3k4/1pP5/8/8/4K3 b - c3 0 1")
    assert gs.in_check is True

    ep_capture = Move((4, 1), (5, 2), gs)  # b4xc3 e.p.
    gs.checkMoveValidity(ep_capture)
    assert ep_capture.isEnPassant is True
    assert ep_capture.valid is True


def test_promotion_with_unset_promoted_piece_simulates_queen_safely():
    # White king on e1 is in check from Black rook on e8; White pawn on d7 captures e8 with promotedPiece=None
    gs = GameState.from_fen("4r2k/3P4/8/8/8/8/8/4K3 w - - 0 1")
    assert gs.in_check is True

    promo_capture = Move((1, 3), (0, 4), gs)  # d7xe8 (promotedPiece still None pre-dialog)
    assert promo_capture.promotedPiece is None
    gs.checkMoveValidity(promo_capture)
    assert promo_capture.isPawnPromotion is True
    assert promo_capture.valid is True


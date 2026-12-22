from src.game_engine import CastlingRights, GameState
from src.moves import Move


def test_castling_rights_copy_and_to_fen():
    cr = CastlingRights(wks=True, wqs=False, bks=False, bqs=True)
    clone = cr.copy()
    assert clone == cr
    assert clone is not cr
    assert cr.to_fen() == "Kq"

    clone.wks = False
    assert cr.wks is True
    assert clone.to_fen() == "q"
    assert CastlingRights(False, False, False, False).to_fen() == "-"


def test_moving_one_rook_revokes_only_that_wing_and_undo_restores():
    gs = GameState.from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

    # White moves h1 rook to g1: revokes wks only, preserves wqs/bks/bqs
    h1_g1 = Move((7, 7), (7, 6), gs)
    gs.checkMoveValidity(h1_g1)
    assert h1_g1.valid is True
    gs.makeMove(h1_g1)
    assert gs.castlingRights == CastlingRights(wks=False, wqs=True, bks=True, bqs=True)

    # Black moves a8 rook to b8: revokes bqs only, preserves wqs/bks
    a8_b8 = Move((0, 0), (0, 1), gs)
    gs.checkMoveValidity(a8_b8)
    assert a8_b8.valid is True
    gs.makeMove(a8_b8)
    assert gs.castlingRights == CastlingRights(wks=False, wqs=True, bks=True, bqs=False)

    # Undo both moves and confirm exact restoration at each step
    gs.undoMove()
    assert gs.castlingRights == CastlingRights(wks=False, wqs=True, bks=True, bqs=True)
    gs.undoMove()
    assert gs.castlingRights == CastlingRights(wks=True, wqs=True, bks=True, bqs=True)


def test_capturing_unmoved_rook_revokes_only_captured_wing_and_undo_restores():
    # White bishop on b7 can capture Black's unmoved rook on a8
    gs = GameState.from_fen("r3k2r/1B6/8/8/8/8/8/R3K2R w KQkq - 0 1")
    capture_a8 = Move((1, 1), (0, 0), gs)  # Bb7xa8
    gs.checkMoveValidity(capture_a8)
    assert capture_a8.valid is True
    gs.makeMove(capture_a8)

    assert gs.castlingRights == CastlingRights(wks=True, wqs=True, bks=True, bqs=False)

    gs.undoMove()
    assert gs.castlingRights == CastlingRights(wks=True, wqs=True, bks=True, bqs=True)


def test_king_move_revokes_both_wings_for_that_player_only():
    gs = GameState.from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    ke1_e2 = Move((7, 4), (6, 4), gs)
    gs.checkMoveValidity(ke1_e2)
    assert ke1_e2.valid is True
    gs.makeMove(ke1_e2)

    assert gs.castlingRights == CastlingRights(wks=False, wqs=False, bks=True, bqs=True)

    gs.undoMove()
    assert gs.castlingRights == CastlingRights(wks=True, wqs=True, bks=True, bqs=True)


def test_opposite_wing_castling_remains_legal_after_one_rook_moves():
    # White moved h1 rook earlier -> only Q castling right remains
    gs = GameState.from_fen("4k3/8/8/8/8/8/8/R3K1R1 w Q - 0 1")

    ks_castle = Move((7, 4), (7, 6), gs)
    gs.checkMoveValidity(ks_castle)
    assert ks_castle.valid is False

    qs_castle = Move((7, 4), (7, 2), gs)
    gs.checkMoveValidity(qs_castle)
    assert qs_castle.valid is True
    assert qs_castle.isCastling is True


def test_queenside_castling_blocked_by_b_file_occupancy():
    # White b1 occupied by knight while c1 and d1 are empty
    gs_white = GameState.from_fen("4k3/8/8/8/8/8/8/RN2K2R w KQ - 0 1")
    w_qs = Move((7, 4), (7, 2), gs_white)
    gs_white.checkMoveValidity(w_qs)
    assert w_qs.valid is False

    # Black b8 occupied by knight while c8 and d8 are empty
    gs_black = GameState.from_fen("rn2k2r/8/8/8/8/8/8/4K3 b kq - 0 1")
    b_qs = Move((0, 4), (0, 2), gs_black)
    gs_black.checkMoveValidity(b_qs)
    assert b_qs.valid is False


def test_queenside_castling_allowed_when_b_file_is_attacked_but_empty():
    # Black rook on b7 attacks b1, while e1, d1, c1 are unattacked and b1/c1/d1 are empty
    gs = GameState.from_fen("4k3/1r6/8/8/8/8/8/R3K2R w KQ - 0 1")
    w_qs = Move((7, 4), (7, 2), gs)
    gs.checkMoveValidity(w_qs)
    assert w_qs.valid is True


def test_castling_out_of_check_is_rejected():
    # Black rook on e8 checks White king on e1
    gs_white = GameState.from_fen("4r2k/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    for end_col in (2, 6):
        m = Move((7, 4), (7, end_col), gs_white)
        gs_white.checkMoveValidity(m)
        assert m.valid is False

    # White rook on e1 checks Black king on e8
    gs_black = GameState.from_fen("r3k2r/8/8/8/8/8/8/4R2K b kq - 0 1")
    for end_col in (2, 6):
        m = Move((0, 4), (0, end_col), gs_black)
        gs_black.checkMoveValidity(m)
        assert m.valid is False


def test_castling_through_attacked_transit_squares_is_rejected():
    # Black rooks on d7 and f7 attack White transit squares d1 and f1
    gs_white = GameState.from_fen("4k3/3r1r2/8/8/8/8/8/R3K2R w KQ - 0 1")
    for end_col in (2, 6):
        m = Move((7, 4), (7, end_col), gs_white)
        gs_white.checkMoveValidity(m)
        assert m.valid is False

    # White rooks on d2 and f2 attack Black transit squares d8 and f8
    gs_black = GameState.from_fen("r3k2r/8/8/8/8/8/3R1R2/4K3 b kq - 0 1")
    for end_col in (2, 6):
        m = Move((0, 4), (0, end_col), gs_black)
        gs_black.checkMoveValidity(m)
        assert m.valid is False


def test_castling_into_attacked_or_enemy_occupied_destination_is_rejected():
    # Black rook on g7 attacks g1
    gs_attacked = GameState.from_fen("4k3/6r1/8/8/8/8/8/R3K2R w KQ - 0 1")
    ks = Move((7, 4), (7, 6), gs_attacked)
    gs_attacked.checkMoveValidity(ks)
    assert ks.valid is False

    # Enemy knight occupies g1
    gs_occupied = GameState.from_fen("4k3/8/8/8/8/8/8/R3K1nR w KQ - 0 1")
    ks_occ = Move((7, 4), (7, 6), gs_occupied)
    gs_occupied.checkMoveValidity(ks_occ)
    assert ks_occ.valid is False

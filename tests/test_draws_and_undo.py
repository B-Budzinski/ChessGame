import pytest
from src.game_engine import GameState
from src.moves import Move


def _play_uci(gs: GameState, uci: str) -> Move:
    legal = {m.getChessNotation(): m for m in gs.get_all_possible_moves()}
    assert uci in legal, f"Move {uci} not in legal moves {sorted(legal)}"
    move = legal[uci]
    gs.makeMove(move)
    return move


def test_halfmove_clock_and_fullmove_number_transitions():
    gs = GameState()
    assert gs.halfmoveClock == 0
    assert gs.fullmoveNumber == 1

    # 1. Nf3 Nf6 -> quiet knight moves increment halfmoveClock; Black move increments fullmoveNumber
    _play_uci(gs, "g1f3")
    assert gs.halfmoveClock == 1
    assert gs.fullmoveNumber == 1

    _play_uci(gs, "g8f6")
    assert gs.halfmoveClock == 2
    assert gs.fullmoveNumber == 2

    # 2. e4 -> pawn push resets halfmoveClock
    _play_uci(gs, "e2e4")
    assert gs.halfmoveClock == 0
    assert gs.fullmoveNumber == 2

    # 2... Nxe4 -> capture keeps halfmoveClock at 0 and increments fullmoveNumber
    _play_uci(gs, "f6e4")
    assert gs.halfmoveClock == 0
    assert gs.fullmoveNumber == 3


def test_stalemate_sets_draw_and_stalemate_flags():
    # White Qc6 triggers stalemate on Black king at a8 after Qc7 -> Qb6? Let's play K+Q stalemate: ka8, Kc6, Qc7 -> Qb6
    gs = GameState.from_fen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1")
    assert gs.draw is False
    _play_uci(gs, "c7b6")
    assert gs.stalemate is True
    assert gs.draw is True
    assert gs.drawReason == "stalemate"
    assert gs.checkmate is False


def test_fifty_move_rule_draw_and_checkmate_precedence():
    # halfmoveClock = 99: one quiet move without checkmate triggers fifty-move-rule draw
    gs = GameState.from_fen("7k/8/8/8/8/8/8/R3K3 w - - 99 60")
    assert gs.draw is False
    _play_uci(gs, "a1b1")
    assert gs.halfmoveClock == 100
    assert gs.draw is True
    assert gs.drawReason == "fifty-move-rule"

    # Checkmate on the 100th halfmove takes precedence over the 50-move draw
    gs_mate = GameState.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 60")
    _play_uci(gs_mate, "a1a8")
    assert gs_mate.halfmoveClock == 100
    assert gs_mate.checkmate is True
    assert gs_mate.draw is False
    assert gs_mate.drawReason is None


def test_threefold_repetition_from_start_and_legal_ep_distinction():
    gs = GameState()
    sequence = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "f6g8"]
    # Play two full cycles returning to the starting position twice (total 3 occurrences)
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        _play_uci(gs, uci)
        assert gs.draw is False
    for uci in ["g1f3", "g8f6", "f3g1"]:
        _play_uci(gs, uci)
        assert gs.draw is False
    _play_uci(gs, "f6g8")
    assert gs.draw is True
    assert gs.drawReason == "threefold-repetition"

    # Legal en-passant distinction:
    # Black pawn on d4, White plays e2-e4. Now e3 is LEGALLY capturable by d4xe3!
    # So the immediate post-e2e4 position has ep_key=(5,4). After shuffling knights twice,
    # e3 is no longer capturable (ep_key=()), so the first return is occurrence #1 of the non-EP key,
    # the second return is occurrence #2 (NOT draw yet!), and the third return is occurrence #3 (draw!).
    gs_ep = GameState.from_fen("6nk/8/8/8/3p4/8/4P3/6NK w - - 0 1")
    _play_uci(gs_ep, "e2e4")  # Occurrence with legal EP available
    # Cycle 1 back to same piece layout (now without EP -> count 1 of non-EP key)
    for uci in ["g8f6", "g1f3", "f6g8", "f3g1"]:
        _play_uci(gs_ep, uci)
    assert gs_ep.draw is False
    # Cycle 2 back to same piece layout (count 2 of non-EP key -> still NOT 3-fold!)
    for uci in ["g8f6", "g1f3", "f6g8", "f3g1"]:
        _play_uci(gs_ep, uci)
    assert gs_ep.draw is False
    # Cycle 3 back to same piece layout (count 3 of non-EP key -> NOW 3-fold draw!)
    for uci in ["g8f6", "g1f3", "f6g8", "f3g1"]:
        _play_uci(gs_ep, uci)
    assert gs_ep.draw is True
    assert gs_ep.drawReason == "threefold-repetition"


@pytest.mark.parametrize(
    "fen,expected_draw",
    [
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", True),          # K vs K
        ("4k3/8/8/8/8/5N2/8/4K3 w - - 0 1", True),        # K+N vs K
        ("4k3/3n4/8/8/8/8/8/4K3 w - - 0 1", True),        # K vs K+N
        ("4k3/8/8/8/8/2B5/8/4K3 w - - 0 1", True),        # K+B vs K
        ("4k3/2b5/8/8/8/2B5/8/4K3 w - - 0 1", True),      # K+B vs K+B (c7 dark (1+2=3), c3 dark (5+2=7)) -> same color!
        ("4k3/3b4/8/8/8/2B5/8/4K3 w - - 0 1", False),     # K+B vs K+B (d7 light (1+3=4), c3 dark (5+2=7)) -> opposite color!
        ("4k3/3n4/8/8/8/5N2/8/4K3 w - - 0 1", False),     # K+N vs K+N
        ("4k3/8/8/8/8/4NN2/8/4K3 w - - 0 1", False),      # K+2N vs K
        ("4k3/8/8/8/8/2B2N2/8/4K3 w - - 0 1", False),     # K+B+N vs K
        ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", False),       # K+P vs K
    ],
)
def test_insufficient_material_detection(fen: str, expected_draw: bool):
    gs = GameState.from_fen(fen)
    assert gs.draw is expected_draw
    if expected_draw:
        assert gs.drawReason == "insufficient-material"
    else:
        assert gs.drawReason is None


def test_multi_step_undo_from_checkmate_restores_all_snapshots():
    gs = GameState()
    fools_mate = ["f2f3", "e7e5", "g2g4", "d8h4"]
    snapshots = []

    for uci in fools_mate:
        snapshots.append(
            (
                gs.to_fen(),
                {m.getChessNotation() for m in gs.get_all_possible_moves()},
                dict(gs.positionCounts),
                (gs.in_check, gs.checkmate, gs.stalemate, gs.draw, gs.drawReason),
            )
        )
        _play_uci(gs, uci)

    assert gs.in_check is True
    assert gs.checkmate is True
    assert gs.draw is False

    while snapshots:
        expected_fen, expected_moves, expected_counts, expected_flags = snapshots.pop()
        gs.undoMove()
        assert gs.to_fen() == expected_fen
        assert {m.getChessNotation() for m in gs.get_all_possible_moves()} == expected_moves
        assert gs.positionCounts == expected_counts
        assert (gs.in_check, gs.checkmate, gs.stalemate, gs.draw, gs.drawReason) == expected_flags


def test_undo_from_stalemate_fifty_move_threefold_and_insufficient_material():
    # 1. Stalemate undo
    gs_stale = GameState.from_fen("k7/2Q5/2K5/8/8/8/8/8 w - - 4 20")
    pre_fen = gs_stale.to_fen()
    _play_uci(gs_stale, "c7b6")
    assert gs_stale.stalemate is True and gs_stale.draw is True
    gs_stale.undoMove()
    assert (gs_stale.stalemate, gs_stale.draw, gs_stale.drawReason) == (False, False, None)
    assert gs_stale.to_fen() == pre_fen

    # 2. Fifty-move rule undo
    gs_50 = GameState.from_fen("7k/8/8/8/8/8/4P3/R3K3 w - - 99 60")
    _play_uci(gs_50, "a1b1")
    assert gs_50.draw is True and gs_50.drawReason == "fifty-move-rule"
    gs_50.undoMove()
    assert gs_50.halfmoveClock == 99
    assert gs_50.draw is False and gs_50.drawReason is None
    _play_uci(gs_50, "e2e3")
    assert gs_50.halfmoveClock == 0 and gs_50.draw is False

    # 3. Threefold repetition undo and re-trigger
    gs_rep = GameState()
    rep_moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    for uci in rep_moves:
        _play_uci(gs_rep, uci)
    assert gs_rep.draw is True and gs_rep.drawReason == "threefold-repetition"
    gs_rep.undoMove()
    assert gs_rep.draw is False and gs_rep.drawReason is None
    # Re-playing the 8th ply immediately triggers threefold repetition again
    _play_uci(gs_rep, "f6g8")
    assert gs_rep.draw is True and gs_rep.drawReason == "threefold-repetition"

    # 4. Insufficient material capture undo
    gs_mat = GameState.from_fen("4k3/8/8/8/8/8/4p3/4K3 w - - 0 40")
    assert gs_mat.draw is False
    _play_uci(gs_mat, "e1e2")
    assert gs_mat.draw is True and gs_mat.drawReason == "insufficient-material"
    gs_mat.undoMove()
    assert gs_mat.draw is False and gs_mat.drawReason is None
    assert gs_mat.to_fen() == "4k3/8/8/8/8/8/4p3/4K3 w - - 0 40"


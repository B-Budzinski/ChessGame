import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame as p
import pytest

import main as chess_main
from src.constants import GameConstants
from src.game_engine import GameState
from src.resource_manager import ResourceManager
from src.ui_renderer import UIRenderer


@pytest.fixture(scope="module")
def headless_ui():
    p.init()
    screen = p.display.set_mode((int(GameConstants.WIDTH), int(GameConstants.HEIGHT)))
    ResourceManager.load_images()
    renderer = UIRenderer(screen)
    yield screen, renderer
    p.quit()


def _square_center_px(row: int, col: int) -> tuple[int, int]:
    sq = int(GameConstants.SQ_SIZE)
    return (col * sq + sq // 2, row * sq + sq // 2)


def test_ui_renderer_renders_draw_and_terminal_messages(headless_ui, monkeypatch):
    _, renderer = headless_ui
    rendered_messages: list[str] = []
    orig_draw_text = renderer.draw_text

    def spy_draw_text(text: str) -> None:
        rendered_messages.append(text)
        orig_draw_text(text)

    monkeypatch.setattr(renderer, "draw_text", spy_draw_text)

    # Insufficient material
    gs_insuff = GameState.from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    renderer.draw_game_state(gs_insuff, ())
    assert rendered_messages[-1] == "Draw by insufficient material!"

    # Fifty-move rule
    gs_fifty = GameState.from_fen("7k/8/8/8/8/8/8/R3K3 w - - 100 60")
    renderer.draw_game_state(gs_fifty, ())
    assert rendered_messages[-1] == "Draw by 50-move rule!"

    # Threefold repetition
    gs_rep = GameState()
    for start, end in [
        ((7, 6), (5, 5)), ((0, 6), (2, 5)),
        ((5, 5), (7, 6)), ((2, 5), (0, 6)),
        ((7, 6), (5, 5)), ((0, 6), (2, 5)),
        ((5, 5), (7, 6)), ((2, 5), (0, 6)),
    ]:
        m = chess_main.game_engine.Move(start, end, gs_rep)
        gs_rep.checkMoveValidity(m)
        gs_rep.makeMove(m)
    renderer.draw_game_state(gs_rep, ())
    assert rendered_messages[-1] == "Draw by threefold repetition!"

    # Stalemate
    gs_stale = GameState.from_fen("k7/8/1QK5/8/8/8/8/8 b - - 0 1")
    renderer.draw_game_state(gs_stale, ())
    assert rendered_messages[-1] == "Stalemate!"


def test_terminal_draw_blocks_click_moves_while_z_undo_restores_play(headless_ui):
    _, renderer = headless_ui
    # Position at halfmoveClock=99: White plays Ra1-b1 (reaching 100 -> fifty-move-rule draw)
    gs = GameState.from_fen("7k/8/8/8/8/8/4P3/R3K3 w - - 99 60")
    sq_selected = ()
    clicks: list[tuple[int, int]] = []

    for row, col in [(7, 0), (7, 1)]:  # Ra1 -> b1
        ev = p.event.Event(p.MOUSEBUTTONDOWN, {"pos": _square_center_px(row, col), "button": 1})
        _, sq_selected, clicks = chess_main.handle_event(ev, gs, renderer, sq_selected, clicks)

    assert gs.draw is True
    assert gs.drawReason == "fifty-move-rule"
    drawn_fen = gs.to_fen()
    assert len(gs.moveLog) == 1

    # Attempt a Black king click-move Kh8->g8 ((0,7) -> (0,6)): must be ignored while gs.draw is True
    for row, col in [(0, 7), (0, 6)]:
        ev = p.event.Event(p.MOUSEBUTTONDOWN, {"pos": _square_center_px(row, col), "button": 1})
        _, sq_selected, clicks = chess_main.handle_event(ev, gs, renderer, sq_selected, clicks)

    assert gs.to_fen() == drawn_fen
    assert len(gs.moveLog) == 1
    assert sq_selected == () and clicks == []

    # Press 'z' to undo out of the terminal draw state
    undo_ev = p.event.Event(p.KEYDOWN, {"key": p.K_z})
    _, sq_selected, clicks = chess_main.handle_event(undo_ev, gs, renderer, sq_selected, clicks)
    assert gs.draw is False
    assert len(gs.moveLog) == 0

    # Now White can click-play pawn e2->e3 ((6,4) -> (5,4)) and reset the halfmove clock
    for row, col in [(6, 4), (5, 4)]:
        ev = p.event.Event(p.MOUSEBUTTONDOWN, {"pos": _square_center_px(row, col), "button": 1})
        _, sq_selected, clicks = chess_main.handle_event(ev, gs, renderer, sq_selected, clicks)

    assert len(gs.moveLog) == 1
    assert gs.halfmoveClock == 0
    assert gs.draw is False

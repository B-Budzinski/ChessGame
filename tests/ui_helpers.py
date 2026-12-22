"""Shared helpers for headless Pygame tests."""
import pygame as p

from src.ai.game_controller import AIGameController
from src.constants import GameConstants
from src.menu_state import logical_to_screen

SIZE = (int(GameConstants.WIDTH), int(GameConstants.HEIGHT))
SQ = int(GameConstants.SQ_SIZE)


def square(name: str) -> tuple[int, int]:
    """Board coordinates of an algebraic square, e.g. ``a8`` -> ``(0, 0)``."""
    return 8 - int(name[1]), "abcdefgh".index(name[0])


def screen_click(s_row: int, s_col: int) -> p.event.Event:
    pos = (s_col * SQ + SQ // 2, s_row * SQ + SQ // 2)
    return p.event.Event(p.MOUSEBUTTONDOWN, {"pos": pos, "button": 1})


def board_click(name: str, flip_board: bool = False) -> p.event.Event:
    """Click the place on screen where the named square is drawn."""
    return screen_click(*logical_to_screen(*square(name), flip_board))


def key(k: int) -> p.event.Event:
    return p.event.Event(p.KEYDOWN, {"key": k})


def menu_click(menu, label: str) -> p.event.Event:
    (button,) = [b for b in menu.buttons() if b.label == label]
    return p.event.Event(p.MOUSEBUTTONDOWN, {"pos": button.rect.center, "button": 1})


def tick(app, *events: p.event.Event) -> None:
    """Post events and run one frame."""
    for event in events:
        p.event.post(event)
    app.tick()


def make_controller(tmp_path, predictor=None, **kwargs) -> AIGameController:
    """Controller whose checkpoint 'loads' as the given stub predictor."""
    path = tmp_path / "stub.pt"
    path.touch()
    kwargs.setdefault("min_move_delay_sec", 0.0)
    kwargs.setdefault("temperature", 0.0)
    return AIGameController(path, load_predictor=lambda _: predictor, **kwargs)

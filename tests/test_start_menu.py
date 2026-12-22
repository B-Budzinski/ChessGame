import os
from pathlib import Path
import random
import subprocess
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame as p
import pytest
import torch

import main as chess_main
from src.ai.board_encoder import ENCODING_VERSION
from src.ai.game_controller import AIGameController
from src.ai.levels import Level, LevelSettings
from src.ai.model import CHECKPOINT_SCHEMA_VERSION
from src.constants import GameConstants, Player
from src.game_engine import GameState, Move
from src.menu_state import (
    AppScreen,
    GameMode,
    MenuRow,
    MenuState,
    SideChoice,
    logical_to_screen,
    screen_to_logical,
)
from src.resource_manager import ResourceManager
from src.ui_renderer import UIRenderer
from ui_helpers import (
    SIZE,
    SQ,
    board_click,
    key,
    make_controller,
    menu_click,
    screen_click,
    square,
    tick,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def screen():
    p.init()
    surface = p.display.set_mode(SIZE)
    ResourceManager.load_images()
    p.event.clear()
    yield surface
    p.quit()


@pytest.fixture
def make_app(screen):
    controllers = []

    def make(controller):
        controllers.append(controller)
        return chess_main.ChessApp(screen, controller)

    yield make
    for controller in controllers:
        controller.shutdown()


# --- Coordinate helpers -------------------------------------------------------------------


@pytest.mark.parametrize("flip", [False, True])
def test_coordinate_helpers_are_inverse(flip):
    for r in range(8):
        for c in range(8):
            assert screen_to_logical(*logical_to_screen(r, c, flip), flip) == (r, c)


def test_flip_maps_corners():
    assert screen_to_logical(7, 7, True) == square("a8")
    assert screen_to_logical(0, 0, True) == square("h1")
    assert logical_to_screen(*square("a8"), False) == (0, 0)


def test_black_perspective_draws_every_square_through_the_same_transform(screen):
    """The flipped board shows each square's exact pixels at its rotated place."""
    gs = GameState()
    gs.makeMove(Move(square("g1"), square("f3"), gs))
    renderer = UIRenderer(screen)
    renderer.draw_game_state(gs, square("b8"))
    normal = screen.copy()
    renderer.draw_game_state(gs, square("b8"), flip_board=True)

    def pixels(surface, s_row, s_col):
        area = p.Rect(s_col * SQ, s_row * SQ, SQ, SQ)
        return p.image.tobytes(surface.subsurface(area), "RGB")

    for r in range(8):
        for c in range(8):
            assert pixels(screen, *logical_to_screen(r, c, True)) == pixels(normal, r, c)
    assert pixels(screen, 0, 0) != pixels(normal, 0, 0)


# --- Menu selections ----------------------------------------------------------------------


def test_max_fps():
    assert int(GameConstants.MAX_FPS) == 30


def test_mouse_selection():
    menu = MenuState()
    for label in ("Black", "Random", "White", "Black"):
        assert menu.handle_event(menu_click(menu, label)) is False
        assert menu.side_choice == SideChoice(label)
    side_event = menu_click(menu, "White")

    assert menu.handle_event(menu_click(menu, "Human vs Human")) is False
    assert menu.mode == GameMode.HUMAN_VS_HUMAN
    # The side row is gone, so clicking where it was does nothing.
    assert menu.handle_event(side_event) is False
    assert menu.side_choice == SideChoice.BLACK
    assert menu.handle_event(menu_click(menu, "Start Game")) is True


def test_level_selection_with_mouse():
    menu = MenuState()
    assert menu.level == Level.CASUAL
    for label in ("Club", "Expert", "Casual", "Expert"):
        assert menu.handle_event(menu_click(menu, label)) is False
        assert menu.level == Level(label) and menu.focus == MenuRow.LEVEL
        assert [b.label for b in menu.buttons() if menu.is_selected(b)] == [
            "Human vs AI", "White", label,
        ]
    level_event = menu_click(menu, "Club")
    menu.handle_event(menu_click(menu, "Human vs Human"))
    assert MenuRow.LEVEL not in {button.row for button in menu.buttons()}
    menu.handle_event(level_event)  # Nothing is there any more.
    assert menu.level == Level.EXPERT


def test_level_row_has_a_caption(screen):
    menu = MenuState()
    assert menu.mode == GameMode.HUMAN_VS_AI
    UIRenderer(screen).draw_start_menu(menu)

    text = p.font.Font(None, 24).render("Level", True, p.Color("gray30"))
    expected = p.Surface(text.get_size())
    expected.fill(p.Color("gray95"))
    expected.blit(text, (0, 0))
    first = next(button for button in menu.buttons() if button.row == MenuRow.LEVEL)
    area = text.get_rect(bottomleft=(first.rect.left, first.rect.top - 6))
    drawn = p.image.tobytes(screen.subsurface(area), "RGB")
    assert drawn == p.image.tobytes(expected, "RGB")


def test_level_stays_selected_after_escape(make_app, tmp_path):
    app = make_app(make_controller(tmp_path))
    tick(app, menu_click(app.menu, "Expert"), key(p.K_RETURN))
    assert app.screen == AppScreen.PLAYING
    tick(app, key(p.K_ESCAPE))
    assert app.screen == AppScreen.MENU and app.menu.level == Level.EXPERT


def test_only_left_button_activates():
    menu = MenuState()
    event = menu_click(menu, "Start Game")
    wheel = p.event.Event(p.MOUSEBUTTONDOWN, {"pos": event.pos, "button": 4})
    assert menu.handle_event(wheel) is False


def test_keyboard_selection():
    menu = MenuState()
    menu.handle_event(key(p.K_DOWN))
    assert menu.focus == MenuRow.SIDE
    menu.handle_event(key(p.K_RIGHT))
    assert menu.side_choice == SideChoice.BLACK
    menu.handle_event(key(p.K_LEFT))
    menu.handle_event(key(p.K_LEFT))
    assert menu.side_choice == SideChoice.RANDOM
    menu.handle_event(key(p.K_DOWN))
    assert menu.focus == MenuRow.LEVEL
    menu.handle_event(key(p.K_RIGHT))
    assert menu.level == Level.CLUB
    menu.handle_event(key(p.K_LEFT))
    menu.handle_event(key(p.K_LEFT))
    assert menu.level == Level.EXPERT and menu.side_choice == SideChoice.RANDOM
    menu.handle_event(key(p.K_UP))
    menu.handle_event(key(p.K_UP))
    menu.handle_event(key(p.K_RIGHT))
    assert menu.mode == GameMode.HUMAN_VS_HUMAN
    menu.handle_event(key(p.K_DOWN))
    assert menu.focus == MenuRow.START  # The side and level rows are skipped.
    menu.handle_event(key(p.K_RIGHT))
    assert menu.mode == GameMode.HUMAN_VS_HUMAN
    assert menu.handle_event(key(p.K_RETURN)) is True


def test_color_resolution():
    assert MenuState(side_choice=SideChoice.WHITE).resolve_human_color() == Player.WHITE
    assert MenuState(side_choice=SideChoice.BLACK).resolve_human_color() == Player.BLACK
    assert MenuState(mode=GameMode.HUMAN_VS_HUMAN).resolve_human_color() is None
    menu = MenuState(side_choice=SideChoice.RANDOM)
    rng = random.Random(0)
    assert {menu.resolve_human_color(rng) for _ in range(50)} == {Player.WHITE, Player.BLACK}


def test_random_side_starts_game_with_ai_on_the_other_side(make_app, tmp_path):
    app = make_app(make_controller(tmp_path))
    app.menu.side_choice = SideChoice.RANDOM
    app.start_game()
    assert app.screen == AppScreen.PLAYING
    human = app.controller.human_color
    assert human in (Player.WHITE, Player.BLACK)
    assert app.controller.is_ai_turn(app.gs) == (human == Player.BLACK)


# --- Checkpoint guardrail -----------------------------------------------------------------


def _bad_checkpoint(kind: str, tmp_path: Path) -> Path:
    path = tmp_path / f"{kind}.pt"
    if kind == "directory":
        path.mkdir()
    elif kind == "empty":
        path.touch()
    elif kind == "garbage":
        path.write_bytes(b"not a checkpoint" * 100)
    elif kind == "incompatible":
        torch.save({"schema_version": CHECKPOINT_SCHEMA_VERSION + 1}, path)
    elif kind == "incomplete":
        torch.save(
            {"schema_version": CHECKPOINT_SCHEMA_VERSION, "encoding_version": ENCODING_VERSION},
            path,
        )
    return path


@pytest.fixture
def locked_dir(tmp_path):
    path = tmp_path / "locked"
    path.mkdir()
    path.chmod(0)
    yield path
    path.chmod(0o700)  # Let pytest clean up.


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "directory",
        "locked directory",
        "overlong path",
        "empty",
        "garbage",
        "incompatible",
        "incomplete",
    ],
)
def test_unusable_checkpoint_keeps_menu_usable(make_app, tmp_path, locked_dir, kind):
    if kind == "locked directory":
        if os.geteuid() == 0:
            pytest.skip("root can access every directory")
        path = locked_dir / "best.pt"
    elif kind == "overlong path":
        path = tmp_path / ("x" * 5000)
    else:
        path = _bad_checkpoint(kind, tmp_path)
    app = make_app(AIGameController(path))
    tick(app, menu_click(app.menu, "Start Game"))
    assert app.running and app.screen == AppScreen.MENU
    expected = {
        "missing": "not found",
        "directory": "not found",
        "locked directory": "cannot be accessed",
        "overlong path": "cannot be accessed",
    }.get(kind, "corrupt or incompatible")
    assert expected in app.menu.error_message
    assert str(path) in app.menu.error_message and "--checkpoint" in app.menu.error_message

    tick(app, menu_click(app.menu, "Black"))
    assert app.menu.side_choice == SideChoice.BLACK and app.menu.error_message

    tick(app, menu_click(app.menu, "Human vs Human"))
    assert app.menu.error_message is None
    tick(app, menu_click(app.menu, "Start Game"))
    assert app.screen == AppScreen.PLAYING
    assert app.gs.to_fen() == GameState().to_fen()
    assert app.flip_board is False


def test_only_one_level_is_unavailable(make_app, tmp_path):
    (tmp_path / "casual.pt").touch()
    levels = {level: LevelSettings(tmp_path / f"{level.lower()}.pt", 0) for level in Level}
    app = make_app(AIGameController(levels=levels, load_predictor=lambda _: None))
    tick(app, menu_click(app.menu, "Club"), menu_click(app.menu, "Start Game"))
    assert app.screen == AppScreen.MENU
    assert str(tmp_path / "club.pt") in app.menu.error_message
    tick(app, menu_click(app.menu, "Club"))
    assert app.menu.error_message  # Still the same level, so still true.

    tick(app, menu_click(app.menu, "Expert"))
    assert app.menu.error_message is None
    tick(app, key(p.K_RETURN))
    assert str(tmp_path / "expert.pt") in app.menu.error_message

    tick(app, key(p.K_RIGHT))  # Wraps around from Expert.
    assert app.menu.level == Level.CASUAL and app.menu.error_message is None
    tick(app, menu_click(app.menu, "Start Game"))
    assert app.screen == AppScreen.PLAYING


def test_notice_stays_inside_window_for_long_paths(screen):
    font = p.font.Font(None, 24)
    lines = UIRenderer._wrap_text("not found: /" + "very-long-directory/" * 60, font, 440, 5)
    assert len(lines) == 5 and lines[-1].endswith("...")
    assert all(font.size(line)[0] <= 440 for line in lines)


def test_human_vs_human_needs_neither_torch_nor_chess():
    """Block both packages outright, then start a game and play a move."""
    code = """
import sys
sys.modules["torch"] = None
sys.modules["chess"] = None
import pygame as p
import main
from src.ai.game_controller import AIGameController
from src.menu_state import AppScreen, GameMode
from src.resource_manager import ResourceManager
sys.path.insert(0, "tests")
from ui_helpers import SIZE, board_click, key, tick
p.init()
screen = p.display.set_mode(SIZE)
ResourceManager.load_images()
app = main.ChessApp(screen, AIGameController("does-not-exist.pt"))
app.menu.mode = GameMode.HUMAN_VS_HUMAN
tick(app, key(p.K_RETURN))
assert app.screen == AppScreen.PLAYING
tick(app, board_click("e2"), board_click("e4"))
assert len(app.gs.moveLog) == 1
app.controller.shutdown()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


# --- Board orientation --------------------------------------------------------------------


def test_bottom_right_click_as_black_selects_a8(make_app, tmp_path):
    app = make_app(make_controller(tmp_path))
    app.menu.side_choice = SideChoice.BLACK
    app.start_game()
    app.gs.makeMove(Move(square("e2"), square("e4"), app.gs))  # Black to move
    app.handle_event(screen_click(7, 7))
    assert app.sqSelected == (0, 0)
    assert app.gs.board[0][0] == "bR"

    app.handle_event(screen_click(7, 7))  # Deselect, then move e7-e5 from Black's side.
    app.handle_event(board_click("e7", flip_board=True))
    app.handle_event(board_click("e5", flip_board=True))
    assert app.gs.moveLog[-1].getChessNotation() == "e7e5"


def test_two_player_board_faces_the_player_to_move(make_app, tmp_path, monkeypatch):
    app = make_app(make_controller(tmp_path))
    app.menu.mode = GameMode.HUMAN_VS_HUMAN
    app.start_game()
    drawn = []
    draw = app.ui_renderer.draw_game_state

    def spy(*args, flip_board, **kwargs):
        drawn.append(flip_board)
        draw(*args, flip_board=flip_board, **kwargs)

    monkeypatch.setattr(app.ui_renderer, "draw_game_state", spy)

    tick(app, board_click("e2"))
    assert drawn[-1] is False  # Selecting a piece doesn't turn the board.
    tick(app, board_click("e4"))
    assert drawn[-1] is True
    tick(app, board_click("e7", flip_board=True))
    tick(app, board_click("e5", flip_board=True))
    assert drawn[-1] is False
    assert [m.getChessNotation() for m in app.gs.moveLog] == ["e2e4", "e7e5"]

    tick(app, key(p.K_z))
    assert drawn[-1] is True


@pytest.mark.parametrize("side", [SideChoice.WHITE, SideChoice.BLACK])
def test_board_does_not_turn_against_the_ai(make_app, tmp_path, side):
    app = make_app(make_controller(tmp_path))
    app.menu.side_choice = side
    app.start_game()
    for uci in ("e2e4", "e7e5"):
        assert app.flip_board is (side == SideChoice.BLACK)
        app.gs.makeMove(Move(square(uci[:2]), square(uci[2:]), app.gs))
    assert app.flip_board is (side == SideChoice.BLACK)


# --- CLI ----------------------------------------------------------------------------------


def test_cli_defaults_and_overrides():
    args = chess_main.parse_args([])
    assert (args.checkpoint, args.temperature, args.simulations) == (None, None, None)
    args = chess_main.parse_args(
        ["--checkpoint", "x/y.pt", "--temperature", "0", "--simulations", "0"]
    )
    assert (args.checkpoint, args.temperature, args.simulations) == (Path("x/y.pt"), 0.0, 0)


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "warm"])
def test_cli_rejects_bad_temperature(value, capsys):
    with pytest.raises(SystemExit):
        chess_main.parse_args([f"--temperature={value}"])
    assert "temperature" in capsys.readouterr().err

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from concurrent.futures import wait
from dataclasses import asdict
import logging
import threading

import numpy as np
import pygame as p
import pytest
import torch

import main as chess_main
from src.ai.board_encoder import ENCODING_VERSION
from src.ai.game_controller import AIGameController
from src.ai.levels import LEVELS, Level, LevelSettings
from src.ai.model import CHECKPOINT_SCHEMA_VERSION, ModelConfig, TorchPolicyValuePredictor
from src.ai.move_codec import VOCAB_SIZE, encode_uci_move
from src.ai.network import ChessSEResNet
from src.ai.search import SearchCancelled
from src.constants import Player, Square
from src.game_engine import GameState
from src.menu_state import AppScreen, SideChoice
from src.resource_manager import ResourceManager
from ui_helpers import SIZE, board_click, key, make_controller, menu_click, square, tick

TIMEOUT = 30  # Only reached if something hangs.
START_FEN = GameState().to_fen()


class ScriptedPredictor:
    """Prefers the given UCI moves in order; each call waits for ``gate``."""

    def __init__(self, *moves: str, white: bool = False):
        self.moves = list(moves)
        self.white = white
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.threads: list[threading.Thread] = []

    def predict(self, board_tensor):
        self.threads.append(threading.current_thread())
        self.started.set()
        assert self.gate.wait(TIMEOUT)
        logits = np.zeros(VOCAB_SIZE, dtype=np.float32)
        logits[encode_uci_move(self.moves.pop(0), white_to_move=self.white)] = 10.0
        return logits, np.array([0.2, 0.3, 0.5], dtype=np.float32)


class GatedSearchPredictor:
    """Knows nothing about chess; holds the search at its third position until ``gate`` opens."""

    def __init__(self):
        self.calls = 0
        self.gate = threading.Event()
        self.searching = threading.Event()

    def predict(self, board_tensor):
        self.calls += 1
        if self.calls == 3:
            self.searching.set()
            assert self.gate.wait(TIMEOUT)
        return np.zeros(VOCAB_SIZE, dtype=np.float32), np.array([0.3, 0.4, 0.3])


class FailingPredictor:
    def __init__(self):
        self.calls = 0

    def predict(self, board_tensor):
        self.calls += 1
        raise RuntimeError("boom")


@pytest.fixture
def start(tmp_path):
    """Start a game against a predictor through the menu and return the app."""
    p.init()
    screen = p.display.set_mode(SIZE)
    ResourceManager.load_images()
    p.event.clear()
    apps = []

    def _start(predictor, side=SideChoice.WHITE, controller=None, **kwargs):
        controller = controller or make_controller(tmp_path, predictor, **kwargs)
        app = chess_main.ChessApp(screen, controller)
        apps.append((app, predictor))
        app.menu.handle_event(menu_click(app.menu, side.value))
        app.handle_event(key(p.K_RETURN))
        assert app.screen == AppScreen.PLAYING
        return app

    yield _start
    for app, predictor in apps:
        if isinstance(predictor, (ScriptedPredictor, GatedSearchPredictor)):
            predictor.gate.set()
        app.controller.shutdown()
    p.quit()


def play(app, uci: str) -> None:
    flip = app.flip_board
    app.handle_event(board_click(uci[:2], flip))
    app.handle_event(board_click(uci[2:4], flip))


def finish_job(app) -> None:
    """Dispatch if needed, wait for the worker, and apply its result."""
    if not app.controller.thinking:  # A finished job would be applied by this tick already.
        app.tick()
    wait([app.controller._job.future], timeout=TIMEOUT)
    app.tick()


def moves(app) -> list[str]:
    return [m.getChessNotation() for m in app.gs.moveLog]


# --- Turn execution -----------------------------------------------------------------------


def test_ai_opens_as_white_without_blocking(start):
    predictor = ScriptedPredictor("e2e4", white=True)
    predictor.gate.clear()
    app = start(predictor, SideChoice.BLACK)
    for _ in range(5):  # Frames keep running while the worker is stuck.
        app.tick()
        assert app.controller.thinking and moves(app) == []
    predictor.gate.set()
    finish_job(app)
    assert moves(app) == ["e2e4"]
    assert not app.controller.thinking
    assert predictor.threads and threading.main_thread() not in predictor.threads
    app.tick()
    assert not app.controller.thinking  # Human's turn: nothing is dispatched.


def test_ai_replies_as_black(start):
    app = start(ScriptedPredictor("e7e5"))
    app.tick()
    assert not app.controller.thinking
    play(app, "e2e4")
    finish_job(app)
    assert moves(app) == ["e2e4", "e7e5"]


def test_worker_gets_only_a_snapshot_of_the_game(start, monkeypatch):
    calls = []
    app = start(ScriptedPredictor("e7e5"))
    submit = app.controller._executor.submit
    monkeypatch.setattr(
        app.controller._executor, "submit", lambda *a: calls.append(a) or submit(*a)
    )
    play(app, "e2e4")
    finish_job(app)
    ((_, adapter, start_fen, played, _),) = calls
    assert adapter is app.controller._adapter
    assert (start_fen, played) == (START_FEN, ("e2e4",))


def test_worker_replays_the_game_so_that_it_knows_earlier_positions(start, monkeypatch):
    app = start(ScriptedPredictor("h8g8"))
    app.gs = GameState.from_fen("7k/8/8/8/8/8/6PP/3Q3K w - - 4 30")
    adapter, seen = app.controller._adapter, []
    select_move = adapter.select_move
    monkeypatch.setattr(
        adapter, "select_move", lambda gs, **kwargs: seen.append(gs) or select_move(gs, **kwargs)
    )
    play(app, "d1d2")
    finish_job(app)
    (replayed,) = seen
    app.gs.undoMove()
    assert replayed is not app.gs
    assert replayed.to_fen() == app.gs.to_fen()
    assert replayed.positionCounts == app.gs.positionCounts


def test_clicks_are_ignored_during_ai_turn(start):
    predictor = ScriptedPredictor("e7e5")
    predictor.gate.clear()
    app = start(predictor)
    # All in one frame: the clicks after the move arrive before the AI is even dispatched.
    tick(app, board_click("e2"), board_click("e4"), board_click("d7"), board_click("d5"))
    assert moves(app) == ["e2e4"] and app.sqSelected == () and app.playerClicks == []
    tick(app, board_click("d2"))
    assert app.sqSelected == ()
    predictor.gate.set()
    finish_job(app)
    tick(app, board_click("d2"))
    assert moves(app) == ["e2e4", "e7e5"] and app.sqSelected == square("d2")


def test_only_left_button_plays(start):
    app = start(ScriptedPredictor("e7e5"))
    app.handle_event(board_click("e2"))
    for button in (2, 3, 4, 5):  # Middle, right, and wheel up/down.
        event = board_click("e4")
        event.button = button
        app.handle_event(event)
    assert moves(app) == [] and app.sqSelected == square("e2")
    app.handle_event(board_click("e4"))
    assert moves(app) == ["e2e4"]


def test_minimum_move_delay(start):
    now = [100.0]
    app = start(ScriptedPredictor("e7e5"), min_move_delay_sec=0.3, clock=lambda: now[0])
    play(app, "e2e4")
    finish_job(app)
    assert moves(app) == ["e2e4"] and app.controller.thinking
    now[0] += 0.31
    app.tick()
    assert moves(app) == ["e2e4", "e7e5"]


def test_no_ai_move_after_game_over(start):
    app = start(ScriptedPredictor("a7a6"))
    app.gs = GameState.from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    play(app, "g6g7")
    assert app.gs.checkmate
    app.tick()
    assert not app.controller.thinking
    app.handle_event(key(p.K_z))  # The human's mating move alone is taken back.
    assert moves(app) == [] and app.gs.whiteToMove and not app.gs.checkmate


# --- Undo and cancellation ----------------------------------------------------------------


def test_undo_after_reply_takes_back_both_plies(start):
    app = start(ScriptedPredictor("e7e5"))
    play(app, "e2e4")
    finish_job(app)
    app.handle_event(board_click("d2"))
    tick(app, key(p.K_z))
    assert app.gs.to_fen() == START_FEN and app.sqSelected == ()
    app.tick()
    assert not app.controller.thinking


def test_undo_while_thinking_discards_late_result(start):
    predictor = ScriptedPredictor("e7e5", "d7d5")
    predictor.gate.clear()
    app = start(predictor)
    play(app, "e2e4")
    app.tick()
    stale = app.controller._job.future
    assert predictor.started.wait(TIMEOUT)  # Running, so it can no longer be cancelled.

    app.handle_event(key(p.K_z))
    assert app.gs.to_fen() == START_FEN and not app.controller.thinking

    # Move again before the stale result arrives: it is the AI's turn, but not its position.
    play(app, "d2d4")
    app.tick()
    predictor.gate.set()
    assert stale.result(TIMEOUT) == "e7e5"
    finish_job(app)
    assert moves(app) == ["d2d4", "d7d5"]


@pytest.mark.parametrize("action", ["undo", "escape", "quit"])
def test_long_search_stops_early(start, action):
    predictor = GatedSearchPredictor()
    app = start(predictor, simulations=1_000_000)
    play(app, "e2e4")
    app.tick()
    search = app.controller._job.future
    assert predictor.searching.wait(TIMEOUT)

    if action == "quit":
        tick(app, p.event.Event(p.QUIT))
        assert app.running is False
        app.controller.shutdown()  # As main() does on the way out.
    else:
        tick(app, key(p.K_z if action == "undo" else p.K_ESCAPE))
    predictor.gate.set()
    with pytest.raises(SearchCancelled):
        search.result(TIMEOUT)
    assert predictor.calls == 3  # Nothing more was evaluated.

    if action == "quit":
        return
    if action == "escape":
        tick(app, key(p.K_RETURN))
    app.controller._adapter.simulations = 5
    play(app, "d2d4")
    finish_job(app)
    assert moves(app)[0] == "d2d4" and len(moves(app)) == 2
    assert app.controller.error is None


def test_undo_keeps_ai_opening_move_until_black_has_moved(start):
    app = start(ScriptedPredictor("e2e4", "g1f3", white=True), SideChoice.BLACK)
    finish_job(app)
    app.handle_event(key(p.K_z))
    app.tick()
    assert moves(app) == ["e2e4"] and not app.controller.thinking
    play(app, "e7e5")
    finish_job(app)
    assert moves(app) == ["e2e4", "e7e5", "g1f3"]
    app.handle_event(key(p.K_z))
    assert moves(app) == ["e2e4"]


def test_undo_in_human_vs_human_takes_back_one_ply(start):
    app = start(ScriptedPredictor())
    app.handle_event(key(p.K_ESCAPE))
    app.handle_event(menu_click(app.menu, "Human vs Human"))
    app.handle_event(menu_click(app.menu, "Start Game"))
    play(app, "e2e4")
    play(app, "e7e5")
    app.handle_event(key(p.K_z))
    app.tick()
    assert moves(app) == ["e2e4"] and not app.controller.thinking


# --- Difficulty levels --------------------------------------------------------------------


class CountingPredictor:
    """Knows nothing about chess; counts the positions it is asked about."""

    def __init__(self, path):
        self.path = path
        self.calls = 0

    def predict(self, board_tensor):
        self.calls += 1
        return np.zeros(VOCAB_SIZE, dtype=np.float32), np.array([0.3, 0.4, 0.3])


def level_controller(tmp_path, files, **kwargs):
    """Controller with 0, 6 and 12 simulations; returns it and the predictors it loads."""
    loaded = []

    def load(path):
        loaded.append(CountingPredictor(path))
        return loaded[-1]

    for name in files:
        (tmp_path / name).touch()
    levels = {
        level: LevelSettings(tmp_path / name, simulations, temperature)
        for level, name, simulations, temperature in zip(Level, files, (0, 6, 12), (0.1, 0.2, 0.3))
    }
    controller = AIGameController(
        levels=levels, load_predictor=load, min_move_delay_sec=0.0, **kwargs
    )
    return controller, loaded


def play_level(app, level):
    """From the menu, start a game at ``level`` and return the adapter that replied."""
    app.handle_event(menu_click(app.menu, level.value))
    app.handle_event(key(p.K_RETURN))
    assert app.screen == AppScreen.PLAYING
    play(app, "e2e4")
    finish_job(app)
    assert len(moves(app)) == 2
    app.handle_event(key(p.K_ESCAPE))
    return app.controller._adapter


def test_shipped_levels():
    assert [(level.value, s.simulations, s.temperature) for level, s in LEVELS.items()] == [
        ("Casual", 0, 0.5),
        ("Club", 50, 0.5),
        ("Expert", 200, 0.5),
    ]
    assert {str(s.checkpoint) for s in LEVELS.values()} == {
        "checkpoints/lichess-1000-1500/best.pt"
    }


def test_each_level_plays_with_its_own_model_and_budget(start, tmp_path):
    files = ["casual.pt", "club.pt", "expert.pt"]
    controller, loaded = level_controller(tmp_path, files)
    app = start(None, controller=controller)
    app.handle_event(key(p.K_ESCAPE))
    calls = []
    for level, name, temperature in zip(Level, files, (0.1, 0.2, 0.3)):
        adapter = play_level(app, level)
        assert adapter.predictor.path == tmp_path / name
        assert adapter.temperature == temperature
        calls.append(adapter.predictor.calls)
    assert calls[0] == 1  # No search: only the position to move in.
    assert 1 < calls[1] <= 7 < calls[2] <= 13
    play_level(app, Level.CASUAL)
    assert [predictor.path.name for predictor in loaded] == files  # Each was loaded once.


def test_levels_sharing_a_model_load_it_once(start, tmp_path):
    controller, loaded = level_controller(tmp_path, ["same.pt"] * 3)
    app = start(None, controller=controller)
    app.handle_event(key(p.K_ESCAPE))
    budgets = [play_level(app, level).simulations for level in Level]
    assert budgets == [0, 6, 12] and len(loaded) == 1


@pytest.mark.parametrize("option", ["checkpoint", "simulations", "temperature"])
def test_override_replaces_one_setting_in_every_level(start, tmp_path, option):
    files = ["casual.pt", "club.pt", "expert.pt"]
    other = tmp_path / "other.pt"
    other.touch()
    override = {
        "checkpoint": {"checkpoint_path": other},
        "simulations": {"simulations": 0},  # Falsy values must count as given.
        "temperature": {"temperature": 0.0},
    }[option]
    controller, _ = level_controller(tmp_path, files, **override)
    app = start(None, controller=controller)
    app.handle_event(key(p.K_ESCAPE))
    adapters = [play_level(app, level) for level in Level]

    expected = {
        "checkpoint": [tmp_path / name for name in files],
        "simulations": [0, 6, 12],
        "temperature": [0.1, 0.2, 0.3],
    }
    expected[option] = [{"checkpoint": other, "simulations": 0, "temperature": 0.0}[option]] * 3
    assert [a.predictor.path for a in adapters] == expected["checkpoint"]
    assert [a.simulations for a in adapters] == expected["simulations"]
    assert [a.temperature for a in adapters] == expected["temperature"]


# --- Failures -----------------------------------------------------------------------------


def test_worker_failure_is_shown_once_and_undo_recovers(start, monkeypatch):
    predictor = FailingPredictor()
    app = start(predictor)
    banners = []
    monkeypatch.setattr(
        app.ui_renderer, "draw_status", lambda lines, color: banners.append(" ".join(lines))
    )
    play(app, "e2e4")
    finish_job(app)
    for _ in range(5):
        app.tick()
    assert predictor.calls == 1 and not app.controller.thinking
    assert "RuntimeError: boom" in app.controller.error
    assert "boom" in banners[-1] and "Press Z" in banners[-1]

    app.handle_event(key(p.K_z))
    app.tick()
    assert app.gs.to_fen() == START_FEN and app.controller.error is None
    play(app, "e2e4")
    finish_job(app)
    assert predictor.calls == 2

    app.handle_event(key(p.K_ESCAPE))
    app.tick()
    assert app.screen == AppScreen.MENU and app.controller.error is None


def test_failed_opening_move_can_be_retried_with_undo(start):
    predictor = FailingPredictor()
    app = start(predictor, SideChoice.BLACK)
    finish_job(app)
    assert app.controller.error
    app.handle_event(key(p.K_z))
    finish_job(app)
    assert predictor.calls == 2 and app.controller.error


def test_illegal_uci_from_worker_is_an_error(start, monkeypatch):
    monkeypatch.setattr("src.ai.game_controller._compute_uci", lambda *a: "e2e5")
    app = start(None, SideChoice.BLACK)
    finish_job(app)
    assert "e2e5" in app.controller.error and moves(app) == []


# --- Logging ------------------------------------------------------------------------------


def test_ai_turn_logs_only_the_move_played(start, caplog):
    predictor = GatedSearchPredictor()
    predictor.gate.set()
    app = start(predictor, simulations=30)
    play(app, "e2e4")
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        finish_job(app)
        app.tick()
    assert predictor.calls > 20
    assert caplog.messages == [f"Black played {moves(app)[1]}"]


@pytest.mark.parametrize(
    "fen, move, ending",
    [
        ("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", "g6g7", "Checkmate! White wins!"),
        ("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1", "f1f7", "Game drawn: stalemate"),
    ],
)
def test_finished_game_logs_its_ending_once(start, caplog, fen, move, ending):
    app = start(ScriptedPredictor())
    app.gs = GameState.from_fen(fen)
    with caplog.at_level(logging.INFO):
        play(app, move)
        for _ in range(3):
            app.tick()
    assert caplog.messages == [f"White played {move}", ending]


def test_ending_by_the_ai_is_logged_once(start, caplog):
    app = start(ScriptedPredictor("a8a1"))
    app.gs = GameState.from_fen("r5k1/8/8/8/8/8/1P3PPP/6K1 w - - 0 1")
    play(app, "b2b3")
    with caplog.at_level(logging.INFO):
        finish_job(app)
        app.tick()
    assert caplog.messages == ["Black played a8a1", "Checkmate! Black wins!"]


# --- Visual feedback ----------------------------------------------------------------------


def test_thinking_indicator_and_last_move_highlight(start, monkeypatch):
    predictor = ScriptedPredictor("e7e5")
    predictor.gate.clear()
    app = start(predictor)
    renderer, banners, highlights = app.ui_renderer, [], []
    monkeypatch.setattr(renderer, "draw_status", lambda lines, color: banners.append(lines[0]))
    monkeypatch.setattr(renderer, "highlight_square", lambda sq, *_: highlights.append(sq))

    def frame(run=app.tick):
        banners.clear()
        highlights.clear()
        run()
        return list(banners), list(highlights)

    assert frame() == ([], [])
    play(app, "e2e4")
    assert frame() == (["AI thinking..."], [square("e2"), square("e4")])
    predictor.gate.set()
    wait([app.controller._job.future], timeout=TIMEOUT)
    assert frame() == ([], [square("e7"), square("e5")])
    app.handle_event(key(p.K_z))
    assert frame() == ([], [])


# --- Promotion dialog ---------------------------------------------------------------------


@pytest.fixture
def black_promotion(start):
    """Human plays Black with a pawn on a2, about to promote on a1."""
    app = start(ScriptedPredictor("e1e2", white=True), SideChoice.BLACK)
    app.gs = GameState.from_fen("7k/8/8/8/8/8/p6P/4K3 b - - 0 1")
    app.tick()
    return app


def test_black_promotion_from_flipped_board(black_promotion):
    app = black_promotion
    # Dialog options span screen columns 2-5 at mid-height: Q, R, B, N.
    knight = p.event.Event(p.MOUSEBUTTONDOWN, {"pos": (5 * 64 + 32, 256), "button": 1})
    p.event.post(knight)
    play(app, "a2a1")
    assert moves(app) == ["a2a1n"]
    assert app.gs.board[7][0] == Square.bN
    finish_job(app)
    assert moves(app) == ["a2a1n", "e1e2"]


def test_wheel_does_not_choose_a_promotion_piece(black_promotion):
    app = black_promotion
    for column, button in ((2, 4), (3, 1)):  # Scroll over the queen, then click the rook.
        pos = (column * 64 + 32, 256)
        p.event.post(p.event.Event(p.MOUSEBUTTONDOWN, {"pos": pos, "button": button}))
    play(app, "a2a1")
    assert moves(app) == ["a2a1r"]


def test_escape_in_promotion_dialog_returns_to_menu(black_promotion):
    app = black_promotion
    fen = app.gs.to_fen()
    p.event.post(key(p.K_ESCAPE))
    play(app, "a2a1")
    assert app.gs.to_fen() == fen and app.sqSelected == () and app.playerClicks == []
    app.tick()
    assert app.screen == AppScreen.MENU and app.running


def test_quit_in_promotion_dialog_closes_the_game(black_promotion):
    app = black_promotion
    p.event.post(p.event.Event(p.QUIT))
    play(app, "a2a1")
    assert moves(app) == []
    app.tick()
    assert app.running is False


# --- Lifecycle ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    config = ModelConfig(channels=8, blocks=1, se_reduction=2, value_channels=2, value_hidden=4)
    path = tmp_path_factory.mktemp("tiny") / "best.pt"
    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "encoding_version": ENCODING_VERSION,
            "model_config": asdict(config),
            "state_dict": ChessSEResNet(config).state_dict(),
        },
        path,
    )
    return path


def test_full_lifecycle_with_real_checkpoint(start, tiny_checkpoint):
    controller = AIGameController(tiny_checkpoint, min_move_delay_sec=0.0)
    app = start(None, SideChoice.BLACK, controller=controller)
    assert controller.human_color == Player.BLACK
    finish_job(app)
    assert len(app.gs.moveLog) == 1
    reply = app.gs.get_all_possible_moves()[0].getChessNotation()
    play(app, reply)
    finish_job(app)
    assert len(app.gs.moveLog) == 3
    tick(app, key(p.K_z))
    assert len(app.gs.moveLog) == 1

    predictor = controller._adapter.predictor
    tick(app, key(p.K_ESCAPE))
    assert app.screen == AppScreen.MENU
    tick(app, key(p.K_RETURN))
    assert app.screen == AppScreen.PLAYING and app.gs.to_fen() == START_FEN
    assert controller._adapter.predictor is predictor  # The model is not loaded again.
    tick(app, p.event.Event(p.QUIT))
    assert app.running is False


def test_escape_while_thinking_discards_result(start):
    predictor = ScriptedPredictor("e2e4", "d2d4", white=True)
    predictor.gate.clear()
    app = start(predictor, SideChoice.BLACK)
    app.tick()
    stale = app.controller._job.future
    assert predictor.started.wait(TIMEOUT)
    tick(app, key(p.K_ESCAPE))
    assert app.screen == AppScreen.MENU and not app.controller.thinking
    tick(app, key(p.K_RETURN))
    predictor.gate.set()
    assert stale.result(TIMEOUT) == "e2e4"
    finish_job(app)
    assert moves(app) == ["d2d4"]


def test_main_loop_runs_until_quit(monkeypatch, tmp_path):
    p.init()
    p.display.set_mode(SIZE)
    p.event.clear()
    # A later event in the same batch must not undo the quit.
    p.event.post(p.event.Event(p.QUIT))
    p.event.post(key(p.K_z))
    chess_main.main(["--checkpoint", str(tmp_path / "none.pt")])
    assert not p.get_init()


def test_cli_options_reach_the_ai(monkeypatch, tiny_checkpoint):
    """Start an AI game through main() and inspect the model it really loaded."""
    created, loaded = [], []

    def load(path):
        loaded.append(path)
        return TorchPolicyValuePredictor.from_checkpoint(path)

    def make(*args, **kwargs):
        created.append(AIGameController(*args, load_predictor=load, **kwargs))
        return created[-1]

    monkeypatch.setattr(chess_main, "AIGameController", make)
    p.init()
    p.display.set_mode(SIZE)
    p.event.clear()
    p.event.post(key(p.K_RETURN))
    p.event.post(p.event.Event(p.QUIT))
    chess_main.main(["--checkpoint", str(tiny_checkpoint), "--temperature", "0.25",
                     "--simulations", "7"])
    (controller,) = created
    assert loaded == [tiny_checkpoint]
    assert controller._adapter.temperature == 0.25
    assert controller._adapter.simulations == 7

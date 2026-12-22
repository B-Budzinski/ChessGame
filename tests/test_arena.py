from functools import partial
import io
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time

import chess
import chess.pgn
import pytest
import torch

from src.ai.adapter import ChessAIAdapter
from src.ai.arena import (
    OPENING_BOOK,
    ArenaError,
    ArenaOpponent,
    CheckpointOpponent,
    EngineUnavailableError,
    GreedyMaterialOpponent,
    RandomOpponent,
    UCIEngineOpponent,
    estimate_elo,
    play_game,
    play_match,
    play_parallel_match,
    summarize_match,
    write_pgn,
)
from src.ai.board_encoder import ENCODING_VERSION
from src.ai.model import (
    CHECKPOINT_SCHEMA_VERSION,
    ChessSEResNet,
    TorchPolicyValuePredictor,
)
from src.game_engine import GameState
from test_eval_metrics import TINY, mixed_samples, write_test_shard

ROOT = Path(__file__).resolve().parent.parent
FAKE_ENGINE = Path(__file__).resolve().parent / "fake_uci_engine.py"


def save_checkpoint(path, seed):
    torch.manual_seed(seed)
    checkpoint = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "encoding_version": ENCODING_VERSION,
        "model_config": vars(TINY),
        "state_dict": ChessSEResNet(TINY).state_dict(),
    }
    torch.save(checkpoint, path)
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("model") / "best.pt", seed=0)


@pytest.fixture
def fake_engine(tmp_path):
    """Return ``make(mode) -> (binary path, log path)``."""

    def make(mode=""):
        binary, log = tmp_path / f"engine{mode}", tmp_path / f"engine{mode}.log"
        command = shlex.join([sys.executable, str(FAKE_ENGINE), str(log), mode])
        binary.write_text(f"#!/bin/sh\nexec {command}\n")
        binary.chmod(0o755)
        return str(binary), log

    return make


def assert_exited(pids):
    running = set(pids)
    for _ in range(100):
        for pid in tuple(running):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                running.remove(pid)
        if not running:
            return
        time.sleep(0.05)
    pytest.fail(f"processes {running} are still running")


def assert_engine_exited(log, count=1):
    """Check that the ``count`` engines that wrote to ``log`` have all exited."""
    pids = [int(line.split()[1]) for line in log.read_text().splitlines() if line[:4] == "pid "]
    assert len(pids) == count
    assert_exited(pids)


class Scripted(ArenaOpponent):
    name = "scripted"

    def __init__(self, *moves):
        self.moves = moves

    def new_game(self):
        self.remaining = iter(self.moves)

    def choose_uci_move(self, gs, board, rng):
        return next(self.remaining)


# --- Openings --------------------------------------------------------------------------


def test_opening_book_has_25_distinct_legal_lines():
    positions = set()
    for line in OPENING_BOOK:
        board = chess.Board()
        for uci in line:
            board.push_uci(uci)  # Raises on an illegal move.
        positions.add(board.epd())
    assert len(OPENING_BOOK) == len(positions) == 25
    assert {len(line) for line in OPENING_BOOK} == {4}
    assert {line[0] for line in OPENING_BOOK[:4]} == {"e2e4", "d2d4", "c2c4", "g1f3"}


# --- Opponents -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fen, expected",
    [
        ("4k3/8/8/2q1r3/3P4/8/8/K7 w - - 0 1", {"d4c5"}),  # Queen over rook.
        ("3r4/4P3/8/8/8/8/k7/4K3 w - - 0 1", {"e7d8q"}),  # Capture and promote.
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", {"e5d6"}),  # En passant.
        ("4k3/8/8/8/2Q1R3/3p4/8/K7 b - - 0 1", None),  # Nothing to take: any move.
    ],
)
def test_greedy_opponent_takes_the_most_material(fen, expected):
    board = chess.Board(fen)
    expected = expected or {move.uci() for move in board.legal_moves}
    gs = GameState.from_fen(fen)
    chosen = {
        GreedyMaterialOpponent().choose_uci_move(gs, board, random.Random(i)) for i in range(200)
    }
    assert chosen == expected


def test_checkpoint_opponent_uses_the_runtime_adapter(checkpoint):
    player = CheckpointOpponent.from_checkpoint(checkpoint, temperature=0.0)
    adapter = ChessAIAdapter(TorchPolicyValuePredictor.from_checkpoint(checkpoint), temperature=0.0)
    gs = GameState()
    assert player.choose_uci_move(gs, chess.Board(), random.Random(0)) == adapter.select_move(gs).uci


# --- Matches ---------------------------------------------------------------------------


def test_match_pairs_colors_and_ends_every_game_properly(checkpoint, tmp_path):
    model = CheckpointOpponent.from_checkpoint(checkpoint)
    records = play_match(model, RandomOpponent(), num_games=6, openings=OPENING_BOOK[:3])

    for i, record in enumerate(records):
        assert record.model_is_white == (i % 2 == 0)
        assert record.opening == OPENING_BOOK[i // 2] == record.moves[:4]
        board = chess.Board()
        for uci in record.moves:
            assert chess.Move.from_uci(uci) in board.legal_moves
            board.push_uci(uci)
        if record.termination == "ply-cap":
            assert len(record.moves) == 300 and record.result == "1/2-1/2"
        else:
            outcome = board.outcome(claim_draw=True)
            assert outcome is not None and outcome.result() == record.result

    write_pgn(records, tmp_path / "games.pgn")
    with open(tmp_path / "games.pgn", encoding="utf-8") as stream:
        games = list(iter(lambda: chess.pgn.read_game(stream), None))
    assert len(games) == 6
    for game, record in zip(games, records):
        assert not game.errors
        assert tuple(move.uci() for move in game.mainline_moves()) == record.moves
        assert game.headers["Result"] == record.result
        assert game.end().comments == [record.termination]
        assert game.headers["White" if record.model_is_white else "Black"] == model.name


def test_same_seed_replays_the_same_match(checkpoint):
    def moves(seed):
        model = CheckpointOpponent.from_checkpoint(checkpoint)
        games = play_match(model, GreedyMaterialOpponent(), 4, max_plies=40, seed=seed)
        return [game.moves for game in games]

    assert moves(5) == moves(5) != moves(6)


def test_repeated_openings_still_give_different_games():
    records = play_match(
        RandomOpponent(), RandomOpponent(), 4, max_plies=30, openings=OPENING_BOOK[:1]
    )
    assert summarize_match(records)["distinct_games"] == 4


@pytest.mark.parametrize("model_is_white, score", [(True, 0.0), (False, 1.0)])
def test_checkmate_is_scored_for_the_right_side(model_is_white, score):
    white, black = Scripted("f2f3", "g2g4"), Scripted("e7e5", "d8h4")
    players = (white, black) if model_is_white else (black, white)
    record = play_game(*players, model_is_white=model_is_white)
    assert (record.result, record.termination) == ("0-1", "checkmate")
    assert record.model_score == score


def test_draw_rules_and_ply_cap():
    shuffle = play_game(
        Scripted("g1f3", "f3g1", "g1f3", "f3g1"),
        Scripted("g8f6", "f6g8", "g8f6", "f6g8"),
        model_is_white=True,
    )
    assert (shuffle.termination, shuffle.model_score) == ("threefold-repetition", 0.5)
    assert len(shuffle.moves) == 8

    capped = play_game(RandomOpponent(), RandomOpponent(), True, OPENING_BOOK[0], max_plies=6)
    assert (capped.termination, capped.result, len(capped.moves)) == ("ply-cap", "1/2-1/2", 6)
    assert capped.pgn.headers["Termination"] == "adjudication"


def test_illegal_move_stops_the_match():
    with pytest.raises(ArenaError, match="scripted played illegal move 'e2e5'"):
        play_game(Scripted("e2e5"), RandomOpponent(), model_is_white=True)


def test_board_disagreement_stops_the_match(monkeypatch):
    make_move = GameState.makeMove

    def corrupt(self, move):
        make_move(self, move)
        self.halfmoveClock += 1

    monkeypatch.setattr(GameState, "makeMove", corrupt)
    with pytest.raises(ArenaError, match="disagree on position"):
        play_game(RandomOpponent(), RandomOpponent(), model_is_white=True)


def test_legal_move_disagreement_stops_the_match(monkeypatch):
    all_moves = GameState.get_all_possible_moves
    monkeypatch.setattr(GameState, "get_all_possible_moves", lambda self: all_moves(self)[1:])
    with pytest.raises(ArenaError, match="disagree on legal moves"):
        play_game(RandomOpponent(), RandomOpponent(), model_is_white=True)


def test_termination_disagreement_stops_the_match(monkeypatch):
    monkeypatch.setattr(GameState, "drawReason", property(lambda self: None, lambda *_: None),
                        raising=False)  # fmt: skip
    white = Scripted("g1f3", "f3g1", "g1f3", "f3g1")
    black = Scripted("g8f6", "f6g8", "g8f6", "f6g8")
    with pytest.raises(ArenaError, match="termination: None != threefold-repetition"):
        play_game(white, black, model_is_white=True)


@pytest.mark.parametrize("num_games", [0, 1, 3, -2])
def test_unpaired_matches_are_rejected(num_games):
    with pytest.raises(ValueError, match="even"):
        play_match(RandomOpponent(), RandomOpponent(), num_games)


# --- Parallel matches -------------------------------------------------------------------


def searching_model_and_greedy_opponent(checkpoint):
    return CheckpointOpponent.from_checkpoint(checkpoint, simulations=3), GreedyMaterialOpponent()


def test_worker_count_does_not_change_the_games(checkpoint, tmp_path):
    options = {"num_games": 6, "max_plies": 24, "seed": 5}
    build = partial(searching_model_and_greedy_opponent, checkpoint)
    write_pgn(play_match(*build(), **options), tmp_path / "serial.pgn")
    for workers in (1, 4):
        finished = []
        records = play_parallel_match(
            build, workers, **options, on_game=lambda index, _: finished.append(index)
        )
        assert sorted(finished) == list(range(6))
        assert [record.pgn.headers["Round"] for record in records] == list("123456")
        write_pgn(records, tmp_path / "parallel.pgn")
        assert (tmp_path / "parallel.pgn").read_text() == (tmp_path / "serial.pgn").read_text()
        assert summarize_match(records) == summarize_match(play_match(*build(), **options))


class FailsAs(RandomOpponent):
    """Records its process. Fails in the way named by ``how`` as White, and hangs as Black."""

    def __init__(self, how, log):
        self.how = how
        with open(log, "a") as stream:
            stream.write(f"{os.getpid()}\n")

    def choose_uci_move(self, gs, board, rng):
        if not gs.whiteToMove:
            time.sleep(600)
        if self.how == "exit":
            os._exit(3)
        raise RuntimeError("boom")


def failing_players(how, log):
    return FailsAs(how, log), RandomOpponent()


@pytest.mark.parametrize("how, message", [("raise", "RuntimeError: boom"), ("exit", "worker died")])
def test_failing_worker_stops_the_match(tmp_path, how, message):
    """The other worker is stuck in its game, so it has to be stopped."""
    log = tmp_path / "pids"
    with pytest.raises(ArenaError, match=message):
        play_parallel_match(partial(failing_players, how, log), 2, num_games=8, max_plies=20)
    pids = [int(line) for line in log.read_text().split()]
    assert pids and os.getpid() not in pids
    assert_exited(pids)


class StuckAsBlack(RandomOpponent):
    """Hangs as Black. As White, waits for that and then plays, or fails if ``fails``."""

    def __init__(self, fails, folder):
        self.fails = fails
        self.stuck, self.closed = folder / "stuck", folder / "closed"
        self.is_stuck = False

    def choose_uci_move(self, gs, board, rng):
        if not gs.whiteToMove:
            self.is_stuck = True
            self.stuck.write_text(str(os.getpid()))
            time.sleep(600)
        while not self.stuck.exists():
            time.sleep(0.01)
        if self.fails:
            raise RuntimeError("boom")
        return super().choose_uci_move(gs, board, rng)

    def close(self):
        if self.is_stuck:
            self.closed.touch()


def stuck_players(fails, folder):
    return StuckAsBlack(fails, folder), RandomOpponent()


@pytest.mark.parametrize("cause", ["failure", "interrupt"])
def test_stopped_match_terminates_the_remaining_workers(tmp_path, cause):
    """A terminated worker closes its players; one that had to be killed could not."""

    def interrupt(*_):
        raise KeyboardInterrupt

    build = partial(stuck_players, cause == "failure", tmp_path)
    with pytest.raises(ArenaError if cause == "failure" else KeyboardInterrupt):
        play_parallel_match(build, 2, num_games=2, max_plies=6, on_game=interrupt)
    assert (tmp_path / "closed").exists()
    assert_exited([int((tmp_path / "stuck").read_text())])


def test_parallel_match_rejects_bad_requests():
    build = partial(failing_players, "never", os.devnull)
    with pytest.raises(ValueError, match="workers"):
        play_parallel_match(build, 0, num_games=2)
    with pytest.raises(ValueError, match="even"):
        play_parallel_match(build, 2, num_games=3)


# --- UCI engines -----------------------------------------------------------------------


def test_uci_engine_plays_at_the_requested_strength(fake_engine):
    binary, log = fake_engine()
    engine = UCIEngineOpponent(binary, elo=1400, move_time=0.02)
    try:
        assert engine.name == "FakeFish (Elo 1400)"
        records = play_match(RandomOpponent(), engine, 2, max_plies=20)
    finally:
        engine.close()
        engine.close()
    assert [len(record.moves) for record in records] == [20, 20]
    commands = log.read_text().splitlines()
    assert "setoption name UCI_LimitStrength value true" in commands
    assert "setoption name UCI_Elo value 1400" in commands
    assert commands.count("ucinewgame") == 2
    assert "go movetime 20" in commands
    assert_engine_exited(log)


def test_uci_node_limit_replaces_move_time(fake_engine):
    binary, log = fake_engine()
    engine = UCIEngineOpponent(binary, nodes=5)
    engine.choose_uci_move(GameState(), chess.Board(), random.Random(0))
    engine.close()
    assert "go nodes 5" in log.read_text().splitlines()


def test_missing_uci_engine_is_reported(tmp_path):
    not_executable = tmp_path / "engine"
    not_executable.write_text("")
    for binary in ("no-such-engine", str(tmp_path / "missing"), str(not_executable)):
        with pytest.raises(EngineUnavailableError, match="not found"):
            UCIEngineOpponent(binary)


@pytest.mark.parametrize("mode, elo", [("", 1000), ("no-elo", 1400)])
def test_unsupported_elo_is_reported_and_closes_the_engine(fake_engine, mode, elo):
    binary, log = fake_engine(mode)
    with pytest.raises(EngineUnavailableError, match=f"cannot play at Elo {elo}"):
        UCIEngineOpponent(binary, elo=elo)
    assert_engine_exited(log)


@pytest.mark.parametrize("mode", ["crash", "illegal"])
def test_engine_failure_mid_match_propagates_and_can_be_closed(fake_engine, mode):
    binary, log = fake_engine(mode)
    engine = UCIEngineOpponent(binary)
    with pytest.raises(ArenaError, match="FakeFish failed.*\n  FEN: .*\n  moves: "):
        play_match(RandomOpponent(), engine, 2, max_plies=60)
    engine.close()
    assert_engine_exited(log)


# --- Elo -------------------------------------------------------------------------------


def test_mixed_tally_matches_hand_calculation():
    elo = estimate_elo(wins=60, draws=20, losses=20)
    assert elo.diff == pytest.approx(147.19, abs=0.01)
    # Published Wilson 95% interval for 70 out of 100: 0.6042 to 0.7811.
    assert elo.low == pytest.approx(400 * math.log10(0.6042 / 0.3958), abs=0.2)
    assert elo.high == pytest.approx(400 * math.log10(0.7811 / 0.2189), abs=0.2)
    assert elo.capped == (False, False)


@pytest.mark.parametrize("n", [1, 2, 10, 50, 100])
def test_a_better_result_never_lowers_the_estimate(n):
    tallies = [(w, n - w - l, l) for w in range(n + 1) for l in range(n + 1 - w)]
    tallies.sort(key=lambda t: t[0] - t[2])
    estimates = [estimate_elo(*tally) for tally in tallies]
    for worse, better in zip(estimates, estimates[1:]):
        for field in ("low", "diff", "high"):
            assert getattr(better, field) >= getattr(worse, field) - 1e-9


@pytest.mark.parametrize("n", [1, 2, 10, 100])
def test_sweeps_are_finite_and_never_zero_width(n):
    win, loss = estimate_elo(n, 0, 0), estimate_elo(0, 0, n)
    assert win.diff == win.high == pytest.approx(400 * math.log10(2 * n + 1))
    assert win.low < win.diff - 100
    assert win.capped == (n == 1, True)
    assert (loss.diff, loss.low, loss.high) == pytest.approx((-win.diff, -win.high, -win.low))
    assert loss.capped == (True, n == 1)


def test_sweep_interval_tightens_with_more_games():
    lows = [estimate_elo(n, 0, 0).low for n in (1, 2, 10, 100)]
    assert lows == sorted(lows)
    assert lows[0] < 0 < lows[-1]  # One win does not prove the model is stronger.


@pytest.mark.parametrize("tally", [(5, 0, 5), (3, 4, 3), (0, 10, 0), (0, 1, 0), (1, 0, 1)])
def test_even_scores_are_symmetric_around_zero(tally):
    elo = estimate_elo(*tally)
    assert elo.diff == pytest.approx(0.0)
    assert elo.high == pytest.approx(-elo.low)
    assert 20 < elo.high < math.inf


def test_elo_rejects_empty_and_negative_tallies():
    for tally in ((0, 0, 0), (-1, 2, 0)):
        with pytest.raises(ValueError):
            estimate_elo(*tally)


def test_summary_anchors_to_a_known_rating():
    records = play_match(RandomOpponent(), RandomOpponent(), 2, max_plies=10)
    summary = summarize_match(records, opponent_elo=1320)
    assert summary["model_elo"] == pytest.approx(1320 + summary["elo_diff"])
    assert summary["model_elo_ci_95"] == pytest.approx([1320 + e for e in summary["elo_ci_95"]])
    assert summarize_match(records)["model_elo"] is None


# --- CLI -------------------------------------------------------------------------------


def run_cli(*args):
    command = [sys.executable, str(ROOT / "scripts" / "evaluate_model.py"), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True)


def test_cli_reports_dataset_and_match(checkpoint, tmp_path):
    write_test_shard(tmp_path, mixed_samples())
    report_path, pgn_path = tmp_path / "out" / "report.json", tmp_path / "out" / "games.pgn"
    result = run_cli(
        "--checkpoint", checkpoint, "--dataset-dir", tmp_path, "--device", "cpu",
        "--opponent", "greedy-material", "--num-games", 4, "--max-plies", 60,
        "--opponent-elo", 600, "--output-json", report_path, "--output-pgn", pgn_path,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert "endgame" in result.stdout and "Elo diff" in result.stdout

    report = json.loads(report_path.read_text())
    assert report["dataset"]["overall"]["positions"] == 18
    match = report["match"]
    assert match["wins"] + match["draws"] + match["losses"] == match["games"] == 4
    assert match["complete"]
    assert 0 <= match["score_pct"] <= 100
    assert match["elo_ci_95"][0] <= match["elo_diff"] <= match["elo_ci_95"][1]
    assert match["model_elo"] == pytest.approx(600 + match["elo_diff"])
    stream = io.StringIO(pgn_path.read_text())
    assert len(list(iter(lambda: chess.pgn.read_game(stream), None))) == 4


def test_cli_needs_an_engine_only_for_uci_matches(checkpoint, tmp_path):
    common = ["--checkpoint", checkpoint, "--num-games", 2, "--max-plies", 20]
    missing = ["--uci-engine", tmp_path / "missing"]
    baseline = run_cli(*common, "--opponent", "random", *missing)
    assert baseline.returncode == 0, baseline.stderr

    requested = run_cli(*common, "--opponent", "uci", *missing)
    assert requested.returncode == 1
    assert "UCI engine not found" in requested.stderr
    assert "Traceback" not in requested.stderr


def test_cli_plays_checkpoint_and_uci_opponents(checkpoint, fake_engine, tmp_path):
    common = ["--checkpoint", checkpoint, "--num-games", 2, "--max-plies", 20]
    other = save_checkpoint(tmp_path / "other.pt", seed=1)
    versus = run_cli(*common, "--opponent", "checkpoint", "--opponent-checkpoint", other)
    assert versus.returncode == 0, versus.stderr
    assert "best (T=0.5) vs other (T=0.5)" in versus.stdout

    binary, log = fake_engine()
    uci = run_cli(*common, "--opponent", "uci", "--uci-engine", binary, "--uci-elo", 1320)
    assert uci.returncode == 0, uci.stderr
    assert "FakeFish (Elo 1320)" in uci.stdout and "model Elo" in uci.stdout
    assert_engine_exited(log)


def test_cli_node_limit_drops_the_elo_anchor(checkpoint, fake_engine, tmp_path):
    binary, _ = fake_engine()
    common = ["--checkpoint", checkpoint, "--num-games", 2, "--max-plies", 10]
    common += ["--opponent", "uci", "--uci-engine", binary, "--uci-elo", 1400]

    def anchor(name, *args):
        result = run_cli(*common, "--output-json", tmp_path / name, *args)
        assert result.returncode == 0, result.stderr
        return json.loads((tmp_path / name).read_text())["match"]["opponent_elo"]

    assert anchor("time.json") == 1400
    assert anchor("nodes.json", "--uci-nodes", 5) is None
    assert anchor("explicit.json", "--uci-nodes", 5, "--opponent-elo", 900) == 900


def test_cli_keeps_finished_work_when_the_engine_fails(checkpoint, fake_engine, tmp_path):
    write_test_shard(tmp_path, mixed_samples())
    binary, log = fake_engine("crash-in-game-2")
    report_path, pgn_path = tmp_path / "report.json", tmp_path / "games.pgn"
    result = run_cli(
        "--checkpoint", checkpoint, "--dataset-dir", tmp_path, "--device", "cpu",
        "--opponent", "uci", "--uci-engine", binary, "--num-games", 4, "--max-plies", 20,
        "--output-json", report_path, "--output-pgn", pgn_path,
    )  # fmt: skip
    assert result.returncode == 1
    assert "match stopped after 1 games: FakeFish failed" in result.stderr
    assert "Traceback" not in result.stderr
    report = json.loads(report_path.read_text())
    assert report["dataset"]["overall"]["positions"] == 18
    assert (report["match"]["games"], report["match"]["complete"]) == (1, False)
    assert pgn_path.read_text().count("[Event ") == 1
    assert_engine_exited(log)


def test_cli_applies_simulations_to_matches_and_move_matching(checkpoint, tmp_path):
    write_test_shard(tmp_path, mixed_samples(per_phase=2))

    def run(*args):
        path = tmp_path / "report.json"
        result = run_cli(
            "--checkpoint", checkpoint, "--dataset-dir", tmp_path, "--opponent", "greedy-material",
            "--num-games", 4, "--max-plies", 12, "--output-json", path, *args,
        )  # fmt: skip
        assert result.returncode == 0, result.stderr
        return json.loads(path.read_text()), result.stdout

    report, output = run("--simulations", 8, "--workers", 2)
    assert report["simulations"] == 8
    assert report["match"]["model"] == "best (T=0.5, 8 simulations)" and "8 simulations" in output
    assert (report["match"]["games"], report["match"]["complete"]) == (4, True)
    assert report["dataset"]["overall"]["positions"] == 6

    plain, _ = run("--device", "cpu")
    assert plain["simulations"] == 0
    searched, network = report["dataset"]["overall"], plain["dataset"]["overall"]
    assert searched["policy_nll"] == pytest.approx(network["policy_nll"])


def test_cli_keeps_finished_games_when_a_worker_fails(checkpoint, fake_engine, tmp_path):
    """Each engine crashes in its second game."""
    binary, log = fake_engine("crash-in-game-2")
    report_path, pgn_path = tmp_path / "report.json", tmp_path / "games.pgn"
    result = run_cli(
        "--checkpoint", checkpoint, "--opponent", "uci", "--uci-engine", binary, "--workers", 2,
        "--num-games", 8, "--max-plies", 20, "--output-json", report_path, "--output-pgn", pgn_path,
    )  # fmt: skip
    assert result.returncode == 1
    assert "FakeFish failed" in result.stderr and "Traceback" not in result.stderr
    match = json.loads(report_path.read_text())["match"]
    assert match["games"] >= 1 and not match["complete"]
    assert pgn_path.read_text().count("[Event ") == match["games"]
    assert_engine_exited(log, count=log.read_text().count("pid "))


@pytest.mark.parametrize(
    "args, message",
    [
        (["--dataset-dir", "missing"], "manifest not found"),
        (["--opponent", "random", "--temperature", "-1"], "temperature must be"),
        (["--opponent", "uci", "--uci-nodes", "0"], "nodes must be >= 1"),
        (["--opponent", "checkpoint", "--opponent-checkpoint", "missing.pt"], "missing.pt"),
    ],
)
def test_cli_reports_bad_inputs_briefly(checkpoint, args, message, capsys):
    from scripts.evaluate_model import main

    assert main(["--checkpoint", str(checkpoint), *args]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and message in captured.err
    assert captured.out == ""


def _edited(**changes):
    def write(good, path):
        data = torch.load(good, weights_only=True)
        data.update(changes)
        torch.save({key: value for key, value in data.items() if value is not None}, path)

    return write


def _flip_weight_byte(good, path):
    data = bytearray(good.read_bytes())
    weights = torch.load(good, weights_only=True)["state_dict"]["trunk.0.0.weight"]
    data[data.index(weights.numpy().tobytes())] ^= 0xFF
    path.write_bytes(data)


BAD_CHECKPOINTS = {
    "empty": lambda good, path: path.touch(),
    "garbage": lambda good, path: path.write_bytes(b"not a checkpoint" * 100),
    "truncated": lambda good, path: path.write_bytes(good.read_bytes()[:-2000]),
    "flipped byte": _flip_weight_byte,
    "unsafe pickle": lambda good, path: torch.save({"path": Path("x")}, path),
    "other data": lambda good, path: torch.save([1, 2], path),
    "no model_config": _edited(model_config=None),
    "model_config type": _edited(model_config=[16, 1]),
    "model_config name": _edited(model_config={"width": 16}),
    "model_config value type": _edited(model_config={**vars(TINY), "channels": "16"}),
    "model_config range": _edited(model_config={**vars(TINY), "blocks": 0}),
    "model_config too large": _edited(model_config={**vars(TINY), "channels": 10**12}),
    "no state_dict": _edited(state_dict=None),
    "state_dict type": _edited(state_dict=[1]),
    "state_dict value type": _edited(state_dict={"trunk": "x"}),
    "state_dict mismatch": _edited(state_dict={"trunk": torch.zeros(1)}),
}


@pytest.mark.parametrize("kind", BAD_CHECKPOINTS)
def test_cli_reports_unusable_checkpoints_in_one_line(checkpoint, tmp_path, kind, capsys):
    from scripts.evaluate_model import main

    bad = tmp_path / "bad.pt"
    BAD_CHECKPOINTS[kind](checkpoint, bad)
    for args in (
        ["--checkpoint", bad, "--opponent", "random"],
        ["--checkpoint", checkpoint, "--opponent", "checkpoint", "--opponent-checkpoint", bad],
    ):
        assert main([str(arg) for arg in args]) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
        assert str(bad) in captured.err and "weights_only" not in captured.err
        assert captured.out == ""


@pytest.mark.parametrize(
    "args, message",
    [
        ([], "nothing to do"),
        (["--opponent", "random", "--num-games", "3"], "even number"),
        (["--opponent", "random", "--max-plies", "4"], "greater than the 4-ply openings"),
        (["--dataset-dir", "x", "--max-samples", "-1"], "--max-samples"),
        (["--dataset-dir", "x", "--batch-size", "0"], "--batch-size"),
        (["--opponent", "random", "--simulations", "-1"], "--simulations"),
        (["--opponent", "random", "--workers", "0"], "--workers"),
        (["--opponent", "checkpoint"], "requires --opponent-checkpoint"),
        (["--dataset-dir", "x", "--output-pgn", "x.pgn"], "requires --opponent"),
    ],
)
def test_cli_rejects_incomplete_requests(args, message, capsys):
    from scripts.evaluate_model import main

    with pytest.raises(SystemExit):
        main(["--checkpoint", "best.pt", *args])
    assert message in capsys.readouterr().err

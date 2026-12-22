from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading

import chess
import chess.pgn
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
import zstandard

from pgn_helpers import game_url, make_game, urls_for_split, write_archive
from src.ai import dataset as dataset_module
from src.ai.board_encoder import ENCODING_VERSION
from src.ai.dataset import (
    SPLITS,
    DatasetFilterConfig,
    PackedChessDataset,
    PgnSourceError,
    assign_game_split,
    extract_game_id,
    parse_time_control_base_seconds,
    prepare_dataset,
)
from src.ai.move_codec import encode_uci_move
from src.ai.offline_chess import encode_chess_board

ROOT = Path(__file__).resolve().parent.parent


def load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = PackedChessDataset(root, split)
    return tuple(t.numpy() for t in data.get_batch_tensors(np.arange(len(data))))


def expected_samples(pgn: str, skip: int = 4) -> tuple[np.ndarray, list[int], list[bool]]:
    """Independently replay a game into boards, actions, and side-to-move flags."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    boards, actions, turns = [], [], []
    board = game.board()
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= skip:
            boards.append(encode_chess_board(board))
            actions.append(encode_uci_move(move.uci(), white_to_move=board.turn))
            turns.append(board.turn)
        board.push(move)
    return np.stack(boards), actions, turns


def positions(tmp_path: Path, *games: str, **config) -> int:
    archive = write_archive(tmp_path / "in.pgn", list(games))
    manifest = prepare_dataset(archive, tmp_path / "out", DatasetFilterConfig(**config))
    return manifest["stats"]["total_positions"]


# --- Streaming -------------------------------------------------------------------------


@pytest.mark.parametrize("name,frames", [("a.pgn", 1), ("a.pgn.zst", 1), ("a.pgn.zst", 7)])
def test_reads_every_game_from_plain_and_multi_frame_archives(tmp_path, name, frames):
    games = [make_game(game_url(f"g{i}"), seed=i) for i in range(12)]
    archive = write_archive(tmp_path / name, games, frames=frames)

    manifest = prepare_dataset(archive, tmp_path / "out")

    assert manifest["stats"]["games_accepted"] == 12
    assert manifest["stats"]["total_positions"] == 12 * 16


@pytest.fixture
def serve():
    """Return ``serve(name, body, length)``: a URL whose response declares ``length``."""
    responses: dict[str, tuple[bytes, int | None]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body, length = responses[self.path]
            self.send_response(200)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(body)  # The connection closes after this.

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def add(name, body, length):
        responses[f"/{name}"] = (body, length)
        return f"http://127.0.0.1:{server.server_port}/{name}"

    yield add
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("name", ["a.pgn", "a.pgn.zst"])
@pytest.mark.parametrize("send_length", [True, False])
def test_streams_from_http_url(tmp_path, serve, name, send_length):
    games = [make_game(game_url(f"g{i}"), seed=i) for i in range(6)]
    body = write_archive(tmp_path / name, games, frames=3).read_bytes()
    url = serve(name, body, len(body) if send_length else None)
    manifest = prepare_dataset(url, tmp_path / "out")
    assert manifest["complete"] is True
    assert manifest["stats"]["games_accepted"] == 6


def cut_source(kind: str, tmp_path: Path, serve) -> str:
    """Create a 40-game input that ends early, or is damaged, after at least 10 games."""
    games = [make_game(game_url(f"g{i}"), seed=i) for i in range(40)]
    name = "a.pgn" if kind == "http pgn" else "a.pgn.zst"
    path = write_archive(tmp_path / name, games, frames=1 if name == "a.pgn" else 8)
    body = path.read_bytes()
    cut = body[: len(body) * 6 // 10]
    if kind.startswith("http"):
        return serve(name, cut, None if kind == "http zst without length" else len(body))
    path.write_bytes(cut if kind == "local zst" else cut + b"garbage" * 100)
    return str(path)


CUT_KINDS = ["http zst", "http pgn", "http zst without length", "local zst", "damaged local zst"]


@pytest.mark.parametrize("kind", CUT_KINDS)
def test_input_that_ends_early_is_an_error(tmp_path, serve, kind):
    source = cut_source(kind, tmp_path, serve)
    with pytest.raises(PgnSourceError) as error:
        prepare_dataset(source, tmp_path / "out", DatasetFilterConfig(shard_size=50))

    assert source in str(error.value)
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["complete"] is False
    assert 10 <= manifest["stats"]["games_accepted"] < 40
    total = sum(len(PackedChessDataset(tmp_path / "out", s)) for s in SPLITS)
    assert total == manifest["stats"]["total_positions"]


@pytest.mark.parametrize("cap", [{"max_games": 5}, {"max_positions": 75}])
@pytest.mark.parametrize("kind", CUT_KINDS)
def test_cap_reached_before_the_cut_is_a_complete_run(tmp_path, serve, kind, cap):
    source = cut_source(kind, tmp_path, serve)
    manifest = prepare_dataset(source, tmp_path / "out", DatasetFilterConfig(**cap))
    assert manifest["complete"] is True
    assert manifest["stats"]["games_accepted"] == 5


def test_length_mismatch_is_reported_even_between_zstd_frames(tmp_path, serve):
    frames = [
        write_archive(tmp_path / "a.pgn.zst", [make_game(game_url(name))]).read_bytes()
        for name in ("a", "b")
    ]
    url = serve("a.pgn.zst", frames[0], len(frames[0] + frames[1]))
    with pytest.raises(PgnSourceError, match=f"{len(frames[0])} of"):
        prepare_dataset(url, tmp_path / "out")


def test_dropped_connection_names_the_source():
    class Dropping:
        def read(self, size):
            raise ConnectionResetError("reset by peer")

    with pytest.raises(PgnSourceError, match="http://x/a.pgn.*reset by peer"):
        list(dataset_module._read_chunks(Dropping(), "http://x/a.pgn", None))


@pytest.mark.parametrize("cut", [0, 10, -3])
def test_barely_started_and_barely_unfinished_zstd_files_are_errors(tmp_path, cut):
    archive = write_archive(tmp_path / "a.pgn.zst", [make_game()])
    archive.write_bytes(archive.read_bytes()[:cut])
    with pytest.raises(PgnSourceError, match="incomplete"):
        prepare_dataset(archive, tmp_path / "out")


def test_reads_pzstd_archives_with_skippable_and_large_frames(tmp_path):
    # pzstd puts a skippable frame before each data frame. Random comments keep the
    # compressed frames larger than one read, so frames and reads do not line up.
    rng = np.random.default_rng(0)
    games = [
        f"{make_game(game_url(f'g{i}'), seed=i).rstrip()}\n{{{rng.bytes(30_000).hex()}}}\n\n"
        for i in range(6)
    ]
    frames = [zstandard.compress("".join(games[i : i + 2]).encode()) for i in range(0, 6, 2)]
    assert min(map(len, frames)) > 2 * dataset_module._READ_BYTES
    path = tmp_path / "a.pgn.zst"
    path.write_bytes(
        b"".join(struct.pack("<III", 0x184D2A50, 4, len(frame)) + frame for frame in frames)
    )
    with dataset_module.open_pgn_stream(path) as handle:
        assert handle.read() == "".join(games)
    assert prepare_dataset(path, tmp_path / "out")["complete"] is True


def test_position_cap_stops_reading_and_flushes_valid_dataset(tmp_path):
    games = [make_game(game_url(f"g{i}"), seed=i) for i in range(10)]
    archive = write_archive(tmp_path / "a.pgn.zst", games)

    manifest = prepare_dataset(archive, tmp_path / "out", DatasetFilterConfig(max_positions=40))

    assert manifest["complete"] is True
    assert manifest["stats"]["games_seen"] == 3  # 16 + 16 + 8 positions
    assert sum(len(PackedChessDataset(tmp_path / "out", s)) for s in SPLITS) == 40


def test_game_cap(tmp_path):
    games = [make_game(game_url(f"g{i}"), seed=i) for i in range(5)]
    assert positions(tmp_path, *games, max_games=2) == 32


def test_interrupted_stream_leaves_loadable_partial_dataset(tmp_path, monkeypatch):
    games = [make_game(game_url(f"g{i}"), seed=i) for i in range(10)]
    archive = write_archive(tmp_path / "a.pgn", games)
    real_open = dataset_module.open_pgn_stream

    @contextmanager
    def dropping_stream(source):
        with real_open(source) as handle:

            class Dropping:
                lines = 0

                def readline(self):
                    self.lines += 1
                    if self.lines > 60:
                        raise ConnectionError("stream dropped")
                    return handle.readline()

            yield Dropping()

    monkeypatch.setattr(dataset_module, "open_pgn_stream", dropping_stream)
    with pytest.raises(ConnectionError):
        prepare_dataset(archive, tmp_path / "out", DatasetFilterConfig(shard_size=10))

    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    total = sum(len(PackedChessDataset(tmp_path / "out", s)) for s in SPLITS)
    assert manifest["complete"] is False
    assert total == manifest["stats"]["total_positions"] > 0


def test_missing_input_keeps_existing_dataset(tmp_path):
    archive = write_archive(tmp_path / "a.pgn", [make_game()])
    prepare_dataset(archive, tmp_path / "out")
    before = {p: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}

    with pytest.raises(FileNotFoundError):
        prepare_dataset(tmp_path / "typo.pgn", tmp_path / "out")

    assert before == {p: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}


def test_rebuild_replaces_stale_shards(tmp_path):
    assert positions(tmp_path, make_game(plies=40), shard_size=5) == 36
    assert positions(tmp_path, make_game(plies=14), shard_size=5) == 10
    assert len(list((tmp_path / "out").rglob("*_boards.npy"))) == 2


# --- Filtering -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {"WhiteElo": "1650"},
        {"BlackElo": "1650"},
        {"WhiteElo": "999"},
        {"BlackElo": "?"},
        {"TimeControl": "60+0"},
        {"TimeControl": "299+30"},
        {"TimeControl": "-"},
        {"Event": "Casual Rapid game"},
        {"Variant": "Chess960"},
        {"Variant": "Not A Variant"},
        {"Result": "*"},
        {"Termination": "Abandoned"},
        {"Termination": "Rules infraction"},
        {"WhiteTitle": "BOT"},
        {"BlackTitle": "BOT"},
    ],
    ids=lambda h: ",".join(f"{k}={v}" for k, v in h.items()),
)
def test_ineligible_game_is_skipped_beside_eligible_one(tmp_path, headers):
    rejected = make_game(game_url("rejected"), seed=1, **headers)
    accepted = make_game(game_url("accepted"), seed=2)
    assert positions(tmp_path, rejected, accepted, rejected) == 16


@pytest.mark.parametrize("elo", ["1000", "1500"])
def test_elo_band_is_inclusive(tmp_path, elo):
    assert positions(tmp_path, make_game(WhiteElo=elo, BlackElo=elo)) == 16


def test_rejected_games_never_reach_san_parsing(tmp_path, monkeypatch):
    def fail(*args):
        raise AssertionError("SAN parsed for a rejected game")

    monkeypatch.setattr(chess.Board, "parse_san", fail)
    pgn = make_game(WhiteElo="1650")
    assert positions(tmp_path, pgn) == 0


def test_minimum_game_length(tmp_path):
    games = [make_game(game_url("a"), plies=9), make_game(game_url("b"), plies=10)]
    assert positions(tmp_path, *games) == 6


def test_corrupt_game_is_dropped_whole(tmp_path):
    corrupt = make_game(game_url("a")).replace(" 7. ", " 7. Kxh8 ")
    assert "Kxh8" in corrupt
    assert positions(tmp_path, corrupt, make_game(game_url("b"))) == 16


def test_low_clock_plies_are_omitted_per_player(tmp_path):
    # Plies 10+: White has exactly 15s (kept) while Black has 14s (dropped).
    clocks = [600.0] * 10 + [15.0, 14.0] * 5
    pgn = make_game(clocks=clocks)
    archive = write_archive(tmp_path / "a.pgn.zst", [pgn])
    prepare_dataset(archive, tmp_path / "out")

    boards, actions, _ = expected_samples(pgn)
    keep = [i for i in range(16) if clocks[i + 4] >= 15.0]
    got_boards, got_actions, _ = load_split(tmp_path / "out", assign_game_split(game_url("abcd1234")))
    assert len(keep) == 11
    np.testing.assert_array_equal(got_boards, boards[keep])
    assert got_actions.tolist() == [actions[i] for i in keep]


def test_per_game_subsampling_is_seeded(tmp_path):
    config = DatasetFilterConfig(max_positions_per_game=5)
    archive = write_archive(tmp_path / "a.pgn", [make_game(plies=60)])
    split = assign_game_split(game_url("abcd1234"))
    for name in ("one", "two"):
        prepare_dataset(archive, tmp_path / name, config)
    one, two = (load_split(tmp_path / n, split) for n in ("one", "two"))
    assert len(one[1]) == 5
    np.testing.assert_array_equal(one[0], two[0])


@pytest.mark.parametrize(
    "raw,seconds",
    [("600+5", 600), ("300", 300), ("40/7200", 7200), ("-", None), ("?", None), ("", None)],
)
def test_time_control_parsing(raw, seconds):
    assert parse_time_control_base_seconds(raw) == seconds


# --- Splits ----------------------------------------------------------------------------


def test_games_never_cross_splits(tmp_path):
    urls = [url for split in SPLITS for url in urls_for_split(split, 3)]
    games = [make_game(url, plies=60, seed=i) for i, url in enumerate(urls)]
    archive = write_archive(tmp_path / "a.pgn.zst", games)
    # A shard size that does not divide the game length makes games straddle shards.
    manifest = prepare_dataset(archive, tmp_path / "out", DatasetFilterConfig(shard_size=37))

    for i, split in enumerate(SPLITS):
        expected = [expected_samples(pgn) for pgn in games[3 * i : 3 * i + 3]]
        boards, actions, _ = load_split(tmp_path / "out", split)
        np.testing.assert_array_equal(boards, np.concatenate([e[0] for e in expected]))
        assert actions.tolist() == sum((e[1] for e in expected), [])
        assert manifest["splits"][split]["num_games"] == 3


def test_split_ratio_and_determinism():
    splits = [assign_game_split(game_url(f"x{i}")) for i in range(20_000)]
    assert splits == [assign_game_split(game_url(f"x{i}")) for i in range(20_000)]
    assert splits.count("train") / 20_000 == pytest.approx(0.90, abs=0.01)
    assert splits.count("val") / 20_000 == pytest.approx(0.05, abs=0.01)


@pytest.mark.parametrize("site", ["?", "", "lichess.org", "https://lichess.org/"])
def test_shared_site_header_falls_back_to_game_headers(site):
    one = {"Site": site, "White": "alice", "UTCTime": "10:00:00"}
    two = {"Site": site, "White": "carol", "UTCTime": "11:00:00"}
    assert extract_game_id(one) != extract_game_id(two)


# --- Shards and manifest ---------------------------------------------------------------


@pytest.mark.parametrize("result,white,black", [("1-0", 2, 0), ("0-1", 0, 2), ("1/2-1/2", 1, 1)])
def test_outcome_label_is_relative_to_side_to_move(tmp_path, result, white, black):
    pgn = make_game(Result=result)
    prepare_dataset(write_archive(tmp_path / "a.pgn", [pgn]), tmp_path / "out")
    _, _, turns = expected_samples(pgn)
    _, _, wdl = load_split(tmp_path / "out", assign_game_split(game_url("abcd1234")))
    assert wdl.tolist() == [white if turn else black for turn in turns]


def test_shard_files_and_manifest(tmp_path):
    archive = write_archive(tmp_path / "a.pgn", [make_game(plies=24)])
    config = DatasetFilterConfig(shard_size=8, max_elo=1400)
    prepare_dataset(archive, tmp_path / "out", config)

    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["encoding_version"] == ENCODING_VERSION
    assert manifest["filters"]["max_elo"] == 1400
    split = manifest["splits"][assign_game_split(game_url("abcd1234"))]
    assert split["num_positions"] == 20
    assert [s["num_positions"] for s in split["shards"]] == [8, 8, 4]
    for shard in split["shards"]:
        n = shard["num_positions"]
        for key, dtype, shape in (
            ("boards", np.uint8, (n, 137)),
            ("actions", np.int16, (n,)),
            ("wdl", np.uint8, (n,)),
        ):
            array = np.load(tmp_path / "out" / shard[key])
            assert (array.dtype, array.shape) == (dtype, shape)


def test_dataset_rejects_other_encoding_version(tmp_path):
    prepare_dataset(write_archive(tmp_path / "a.pgn", [make_game()]), tmp_path / "out")
    path = tmp_path / "out/manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"encoding_version": 99}))
    with pytest.raises(ValueError, match="encoding_version"):
        PackedChessDataset(tmp_path / "out")


# --- PackedChessDataset and CLI --------------------------------------------------------


@pytest.fixture
def train_dir(tmp_path):
    games = [
        make_game(url, plies=30, seed=i) for i, url in enumerate(urls_for_split("train", 4))
    ]
    archive = write_archive(tmp_path / "a.pgn", games)
    prepare_dataset(archive, tmp_path / "out", DatasetFilterConfig(shard_size=30))
    return tmp_path / "out"


def test_random_access_across_shards(train_dir):
    data = PackedChessDataset(train_dir)
    boards, actions, wdl = load_split(train_dir, "train")
    order = np.random.default_rng(0).permutation(len(data))
    got = data.get_batch_tensors(order)
    np.testing.assert_array_equal(got[0].numpy(), boards[order])
    np.testing.assert_array_equal(got[1].numpy(), actions[order])
    np.testing.assert_array_equal(got[2].numpy(), wdl[order])
    np.testing.assert_array_equal(data[-1][0].numpy(), boards[-1])
    with pytest.raises(IndexError):
        data[len(data)]


def test_dataloader_unpacks_once_per_batch(train_dir, monkeypatch):
    calls = []
    real_unpack = dataset_module.unpack_board_tensors
    monkeypatch.setattr(
        dataset_module,
        "unpack_board_tensors",
        lambda packed: calls.append(len(packed)) or real_unpack(packed),
    )
    batches = list(DataLoader(PackedChessDataset(train_dir), batch_size=64, shuffle=True))
    assert calls == [64, 40]
    boards, actions, wdl = batches[0]
    assert (boards.shape, boards.dtype) == ((64, 18, 8, 8), torch.float32)
    assert (actions.shape, actions.dtype) == ((64,), torch.int64)
    assert (wdl.shape, wdl.dtype) == ((64,), torch.int64)


def test_cli(tmp_path):
    games = [
        make_game(game_url("a"), seed=1),
        make_game(game_url("b"), seed=2, WhiteElo="1550", BlackElo="1550"),
        make_game(game_url("c"), seed=3, WhiteElo="1550", BlackElo="1550", TimeControl="180+0"),
    ]
    archive = write_archive(tmp_path / "a.pgn.zst", games)
    command = [sys.executable, str(ROOT / "scripts/prepare_dataset.py")]
    command += ["--input", str(archive), "--output-dir", str(tmp_path / "out")]
    command += ["--min-elo", "1501", "--max-elo", "1600", "--min-base-seconds", "180"]
    command += ["--max-positions", "20"]
    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["stats"]["total_positions"] == 20
    assert sum(len(PackedChessDataset(tmp_path / "out", s)) for s in SPLITS) == 20


def test_cli_reports_a_cut_input_without_a_traceback(tmp_path):
    archive = write_archive(tmp_path / "a.pgn.zst", [make_game()])
    archive.write_bytes(archive.read_bytes()[:-3])
    command = [sys.executable, str(ROOT / "scripts/prepare_dataset.py")]
    command += ["--input", str(archive), "--output-dir", str(tmp_path / "out")]
    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.splitlines()[-1].startswith(f"error: {archive} ended early")
    assert "Traceback" not in result.stderr

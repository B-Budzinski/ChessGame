"""Streaming Lichess PGN/.pgn.zst shard builder and memory-mapped PyTorch dataset.

Offline ingestion helpers use ``python-chess`` and ``zstandard`` from the ``train``
dependency group; ``torch`` is imported lazily inside :class:`PackedChessDataset`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import http.client
import io
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO
import urllib.parse
import urllib.request

import numpy as np

from src.ai.board_encoder import (
    ENCODING_VERSION,
    PACKED_BOARD_BYTES,
    pack_board_tensors,
    unpack_board_tensors,
)
from src.ai.move_codec import VOCAB_SIZE, encode_uci_move

if TYPE_CHECKING:
    import chess.pgn
    import torch

logger = logging.getLogger(__name__)

SPLITS: tuple[str, str, str] = ("train", "val", "test")
VALID_RESULTS: frozenset[str] = frozenset({"1-0", "0-1", "1/2-1/2"})
EXCLUDED_TERMINATIONS: frozenset[str] = frozenset({"abandoned", "rules infraction"})

# Outcome constants (from active side-to-move perspective)
WDL_LOSS: int = 0
WDL_DRAW: int = 1
WDL_WIN: int = 2


@dataclass(frozen=True)
class DatasetFilterConfig:
    """Filtering and sharding configuration for Lichess human PGN extraction."""

    min_elo: int = 1000
    max_elo: int = 1500
    min_base_seconds: int = 300
    min_game_plies: int = 10
    skip_opening_plies: int = 4
    min_remaining_clk: float = 15.0
    max_positions: int | None = None
    max_games: int | None = None
    max_positions_per_game: int | None = None
    shard_size: int = 250_000
    seed: int = 42

    def __post_init__(self) -> None:
        if self.min_elo < 0 or self.max_elo < self.min_elo:
            raise ValueError(
                f"Invalid Elo band: [{self.min_elo}, {self.max_elo}]"
            )
        if self.min_base_seconds < 0:
            raise ValueError(
                f"min_base_seconds must be >= 0, got {self.min_base_seconds}"
            )
        if self.min_game_plies < 1:
            raise ValueError(
                f"min_game_plies must be >= 1, got {self.min_game_plies}"
            )
        if self.skip_opening_plies < 0:
            raise ValueError(
                f"skip_opening_plies must be >= 0, got {self.skip_opening_plies}"
            )
        if self.min_remaining_clk < 0.0:
            raise ValueError(
                f"min_remaining_clk must be >= 0.0, got {self.min_remaining_clk}"
            )
        if self.shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {self.shard_size}")
        if self.max_positions is not None and self.max_positions < 1:
            raise ValueError(
                f"max_positions must be >= 1 or None, got {self.max_positions}"
            )
        if self.max_games is not None and self.max_games < 1:
            raise ValueError(
                f"max_games must be >= 1 or None, got {self.max_games}"
            )
        if (
            self.max_positions_per_game is not None
            and self.max_positions_per_game < 1
        ):
            raise ValueError(
                "max_positions_per_game must be >= 1 or None, "
                f"got {self.max_positions_per_game}"
            )


def parse_time_control_base_seconds(time_control: str) -> int | None:
    """Extract base clock seconds from a PGN ``TimeControl`` tag (e.g. ``'600+5'``)."""
    raw = time_control.strip()
    if not raw or raw in {"-", "?"}:
        return None
    # Handle standard "base+inc" or plain "base"
    base_part = raw.split("+", 1)[0].strip()
    if "/" in base_part:
        # Tournament format like "40/7200" -> use period seconds
        parts = base_part.split("/", 1)
        base_part = parts[1].strip()
    try:
        base_sec = int(base_part)
    except ValueError:
        return None
    return base_sec if base_sec >= 0 else None


def extract_game_id(headers: Mapping[str, str]) -> str:
    """Build a unique deterministic identifier for a PGN game from its headers."""
    site = headers.get("Site", "").strip()
    # Only a URL with a path identifies one game; a bare venue ("lichess.org",
    # "London ENG") is shared by many games and would send them all to one split.
    parsed = urllib.parse.urlparse(site)
    if parsed.scheme in ("http", "https") and parsed.path.strip("/"):
        return site

    fallback_fields = (
        headers.get("Event", ""),
        headers.get("Date", ""),
        headers.get("UTCDate", ""),
        headers.get("UTCTime", ""),
        headers.get("White", ""),
        headers.get("Black", ""),
        headers.get("WhiteElo", ""),
        headers.get("BlackElo", ""),
        headers.get("Result", ""),
        headers.get("Round", ""),
    )
    return "|".join(field.strip() for field in fallback_fields)


def assign_game_split(game_id: str) -> str:
    """Deterministically route a game ID into ``train`` (90%), ``val`` (5%), or ``test`` (5%)."""
    digest = hashlib.blake2b(game_id.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, byteorder="big") % 10_000
    if bucket < 9_000:
        return "train"
    if bucket < 9_500:
        return "val"
    return "test"


def headers_match_filter(
    headers: Mapping[str, str],
    config: DatasetFilterConfig,
) -> bool:
    """Fast header-only predicate checked BEFORE parsing SAN movetext."""
    variant = headers.get("Variant", "Standard").strip().lower()
    if variant and variant != "standard":
        return False

    if headers.get("SetUp", "0").strip() == "1":
        return False

    event_lower = headers.get("Event", "").strip().lower()
    if "casual" in event_lower or "unrated" in event_lower:
        return False

    # Lichess marks engine accounts with a BOT title; only human play is wanted.
    if "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle")):
        return False

    result = headers.get("Result", "").strip()
    if result not in VALID_RESULTS:
        return False

    termination = headers.get("Termination", "").strip().lower()
    if termination in EXCLUDED_TERMINATIONS:
        return False

    try:
        white_elo = int(headers.get("WhiteElo", "").strip())
        black_elo = int(headers.get("BlackElo", "").strip())
    except ValueError:
        return False

    if not (config.min_elo <= white_elo <= config.max_elo):
        return False
    if not (config.min_elo <= black_elo <= config.max_elo):
        return False

    base_seconds = parse_time_control_base_seconds(headers.get("TimeControl", ""))
    if base_seconds is None or base_seconds < config.min_base_seconds:
        return False

    return True


def outcome_to_active_wdl(result: str, white_to_move: bool) -> int:
    """Convert a PGN ``Result`` string into active-player ``0=Loss, 1=Draw, 2=Win``."""
    if result == "1/2-1/2":
        return WDL_DRAW
    if result == "1-0":
        return WDL_WIN if white_to_move else WDL_LOSS
    if result == "0-1":
        return WDL_LOSS if white_to_move else WDL_WIN
    raise ValueError(f"Unsupported PGN Result: {result!r}")


def _is_http_url(source: str | Path) -> bool:
    return str(source).startswith(("http://", "https://"))


class PgnSourceError(OSError):
    """An input archive ended early, is damaged, or could not be read to its end."""


# Zstd errors discard the output of the chunk they occur in. Small chunks keep that loss, and
# the read-ahead past a requested stopping point, to about one zstd block.
_READ_BYTES: int = 16 * 1024


def _read_chunks(stream: Any, source: str, expected_bytes: int | None) -> Iterator[bytes]:
    """Yield raw bytes, raising if fewer than ``expected_bytes`` arrive."""
    received = 0
    while True:
        try:
            chunk = stream.read(_READ_BYTES)
        except (OSError, http.client.HTTPException) as exc:
            raise PgnSourceError(
                f"Reading {source} failed after {received:,} bytes: {exc!r}"
            ) from exc
        if not chunk:
            break
        received += len(chunk)
        yield chunk
    if expected_bytes is not None and received < expected_bytes:
        raise PgnSourceError(
            f"{source} ended early: received {received:,} of {expected_bytes:,} bytes"
        )


def _decompress_chunks(chunks: Iterator[bytes], source: str) -> Iterator[bytes]:
    """Decompress concatenated zstd frames, raising if the last one is unfinished."""
    import zstandard as zstd

    # Lichess archives are pzstd output: many concatenated frames. ``stream_reader`` can
    # read across them, but cannot tell a finished last frame from a cut one.
    decompressor = zstd.ZstdDecompressor()
    frame = decompressor.decompressobj()
    try:
        for chunk in chunks:
            while chunk:
                if frame.eof:
                    frame = decompressor.decompressobj()
                data = frame.decompress(chunk)
                if data:
                    yield data
                chunk = frame.unused_data
    except zstd.ZstdError as exc:
        raise PgnSourceError(f"{source} is not valid zstd data: {exc}") from exc
    if not frame.eof:
        raise PgnSourceError(f"{source} ended early: its last zstd frame is incomplete")


class _ChunkReader(io.RawIOBase):
    """Raw binary stream over an iterator of non-empty byte chunks."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._pending = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        if not self._pending:
            self._pending = memoryview(next(self._chunks, b""))
        count = min(len(buffer), len(self._pending))
        buffer[:count] = self._pending[:count]
        self._pending = self._pending[count:]
        return count


@contextmanager
def open_pgn_stream(source: str | Path, timeout: float = 30.0) -> Iterator[TextIO]:
    """Stream uncompressed ``.pgn`` or compressed ``.pgn.zst`` from disk or HTTP(S).

    Reading to the end raises :class:`PgnSourceError` if the input turns out to be cut off:
    fewer bytes than the HTTP ``Content-Length``, or an unfinished zstd frame.
    """
    source_str = str(source)
    is_http = _is_http_url(source_str)
    parsed_path = (
        urllib.parse.urlparse(source_str).path if is_http else source_str
    )
    is_zst = parsed_path.lower().endswith(".zst")

    raw_stream: Any
    expected_bytes: int | None = None
    if is_http:
        request = urllib.request.Request(
            source_str,
            headers={"User-Agent": "chess-game-dataset-pipeline/1.0"},
        )
        raw_stream = urllib.request.urlopen(request, timeout=timeout)
        # Parsed Content-Length; None if absent or overridden by chunked encoding.
        expected_bytes = raw_stream.length
    else:
        raw_stream = open(Path(source), "rb")

    with raw_stream:
        chunks = _read_chunks(raw_stream, source_str, expected_bytes)
        if is_zst:
            chunks = _decompress_chunks(chunks, source_str)
        yield io.TextIOWrapper(
            io.BufferedReader(_ChunkReader(chunks), buffer_size=128 * 1024),
            encoding="utf-8",
            errors="replace",
            newline="",
        )


def iter_filtered_games(
    handle: TextIO,
    config: DatasetFilterConfig,
) -> Iterator[tuple[chess.pgn.Game | None, bool]]:
    """Iterate PGN stream, skipping SAN parsing on header-rejected games.

    Yields ``(game, header_accepted)`` tuples where ``header_accepted=False`` means
    the movetext was skipped at header stage without SAN board replay.
    """
    import chess.pgn

    class _HeaderFilteringBuilder(chess.pgn.GameBuilder):
        def __init__(self) -> None:
            super().__init__()
            self.header_accepted = True

        def end_headers(self) -> Any:
            if not headers_match_filter(self.game.headers, config):
                self.header_accepted = False
                return chess.pgn.SKIP
            return super().end_headers()

    while True:
        builder = _HeaderFilteringBuilder()
        game = chess.pgn.read_game(handle, Visitor=lambda: builder)
        if game is None:
            break
        yield (game if builder.header_accepted else None), builder.header_accepted


class _SplitShardWriter:
    """Buffers packed board/action/WDL rows for a single split and flushes `.npy` shards."""

    def __init__(
        self,
        root_dir: Path,
        split: str,
        shard_size: int,
        on_flush: Callable[[], None],
    ) -> None:
        self.root_dir = root_dir
        self.split = split
        self.split_dir = root_dir / split
        self.shard_size = shard_size
        self._on_flush = on_flush

        self.num_games: int = 0
        self.num_positions: int = 0
        self.shard_index: int = 0
        self.shards_meta: list[dict[str, Any]] = []

        self._boards_buf: list[np.ndarray] = []
        self._actions_buf: list[int] = []
        self._wdl_buf: list[int] = []

    def _prepare_dir(self) -> None:
        self.split_dir.mkdir(parents=True, exist_ok=True)

    def add_game_samples(
        self,
        packed_boards: np.ndarray,
        actions: Sequence[int],
        wdls: Sequence[int],
    ) -> None:
        n = len(actions)
        if n == 0:
            return
        self.num_games += 1
        for i in range(n):
            self._boards_buf.append(packed_boards[i])
            self._actions_buf.append(int(actions[i]))
            self._wdl_buf.append(int(wdls[i]))
            if len(self._actions_buf) >= self.shard_size:
                self.flush()

    def flush(self) -> None:
        count = len(self._actions_buf)
        if count == 0:
            return

        self._prepare_dir()
        prefix = f"shard_{self.shard_index:04d}"
        boards_name = f"{prefix}_boards.npy"
        actions_name = f"{prefix}_actions.npy"
        wdl_name = f"{prefix}_wdl.npy"

        boards_arr = np.asarray(self._boards_buf, dtype=np.uint8)
        actions_arr = np.asarray(self._actions_buf, dtype=np.int16)
        wdl_arr = np.asarray(self._wdl_buf, dtype=np.uint8)

        assert boards_arr.shape == (count, PACKED_BOARD_BYTES)
        assert actions_arr.shape == (count,)
        assert wdl_arr.shape == (count,)

        np.save(self.split_dir / boards_name, boards_arr)
        np.save(self.split_dir / actions_name, actions_arr)
        np.save(self.split_dir / wdl_name, wdl_arr)

        self.shards_meta.append(
            {
                "boards": f"{self.split}/{boards_name}",
                "actions": f"{self.split}/{actions_name}",
                "wdl": f"{self.split}/{wdl_name}",
                "num_positions": count,
            }
        )
        self.num_positions += count
        self.shard_index += 1
        self._boards_buf.clear()
        self._actions_buf.clear()
        self._wdl_buf.clear()
        self._on_flush()


def _clean_existing_dataset(output_dir: Path) -> None:
    (output_dir / "manifest.json").unlink(missing_ok=True)
    for split in SPLITS:
        split_dir = output_dir / split
        if split_dir.is_dir():
            for old_file in split_dir.glob("shard_*.npy"):
                old_file.unlink()


def prepare_dataset(
    inputs: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    config: DatasetFilterConfig | None = None,
) -> dict[str, Any]:
    """Stream `.pgn` / `.pgn.zst` inputs and write sharded `.npy` splits + `manifest.json`.

    The manifest is refreshed after every shard flush, so an interrupted run (dropped
    HTTP stream, Ctrl-C) leaves a loadable dataset marked ``"complete": false``. An input
    that ends early raises :class:`PgnSourceError`, unless a cap stopped reading before that.
    """
    import chess

    from src.ai.offline_chess import encode_chess_board

    cfg = DatasetFilterConfig() if config is None else config
    out_path = Path(output_dir)
    if isinstance(inputs, (str, Path)):
        sources: list[str | Path] = [inputs]
    else:
        sources = list(inputs)
    if not sources:
        raise ValueError("At least one input PGN or .pgn.zst source is required")
    # Validate before touching a dataset that may already exist in output_dir.
    for source in sources:
        if not _is_http_url(source) and not Path(source).is_file():
            raise FileNotFoundError(f"PGN input not found: {source}")

    out_path.mkdir(parents=True, exist_ok=True)
    _clean_existing_dataset(out_path)

    rng = np.random.default_rng(cfg.seed)

    games_seen = 0
    games_header_rejected = 0
    games_too_short = 0
    games_corrupt = 0
    games_no_retained_plies = 0
    games_accepted = 0
    total_positions = 0

    def write_manifest(complete: bool = False) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "encoding_version": ENCODING_VERSION,
            "packed_board_bytes": PACKED_BOARD_BYTES,
            "vocab_size": VOCAB_SIZE,
            "complete": complete,
            "sources": [str(s) for s in sources],
            "filters": asdict(cfg),
            "stats": {
                "games_seen": games_seen,
                "games_header_rejected": games_header_rejected,
                "games_too_short": games_too_short,
                "games_corrupt": games_corrupt,
                "games_no_retained_plies": games_no_retained_plies,
                "games_accepted": games_accepted,
                "total_positions": total_positions,
            },
            "splits": {
                split: {
                    "num_games": writer.num_games,
                    "num_positions": writer.num_positions,
                    "shards": writer.shards_meta,
                }
                for split, writer in writers.items()
            },
        }
        tmp_path = out_path / "manifest.json.tmp"
        tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_path / "manifest.json")
        logger.info(
            "%d games seen, %d accepted, %d positions",
            games_seen,
            games_accepted,
            total_positions,
        )
        return manifest

    writers = {
        split: _SplitShardWriter(
            out_path, split=split, shard_size=cfg.shard_size, on_flush=write_manifest
        )
        for split in SPLITS
    }

    stop_requested = False
    completed = False
    try:
        for source in sources:
            if stop_requested:
                break
            with open_pgn_stream(source) as handle:
                for game, header_accepted in iter_filtered_games(handle, cfg):
                    games_seen += 1
                    if not header_accepted or game is None:
                        games_header_rejected += 1
                        continue

                    if game.errors:
                        games_corrupt += 1
                        continue

                    nodes = list(game.mainline())
                    if len(nodes) < cfg.min_game_plies:
                        games_too_short += 1
                        continue

                    result_str = game.headers["Result"].strip()
                    board = game.board()
                    if board.fen() != chess.STARTING_FEN:
                        games_header_rejected += 1
                        continue

                    raw_boards: list[np.ndarray] = []
                    actions: list[int] = []
                    wdls: list[int] = []
                    corrupt_move = False

                    for ply_idx, node in enumerate(nodes):
                        move = node.move
                        if move not in board.legal_moves:
                            corrupt_move = True
                            break

                        eligible = ply_idx >= cfg.skip_opening_plies
                        if eligible:
                            rem_clk = node.clock()
                            if rem_clk is not None and rem_clk < cfg.min_remaining_clk:
                                eligible = False

                        if eligible:
                            white_to_move = board.turn == chess.WHITE
                            raw_boards.append(encode_chess_board(board))
                            actions.append(
                                encode_uci_move(move.uci(), white_to_move=white_to_move)
                            )
                            wdls.append(
                                outcome_to_active_wdl(
                                    result_str, white_to_move=white_to_move
                                )
                            )

                        board.push(move)

                    if corrupt_move:
                        games_corrupt += 1
                        continue

                    if not actions:
                        games_no_retained_plies += 1
                        continue

                    if (
                        cfg.max_positions_per_game is not None
                        and len(actions) > cfg.max_positions_per_game
                    ):
                        chosen = np.sort(
                            rng.choice(
                                len(actions),
                                size=cfg.max_positions_per_game,
                                replace=False,
                            )
                        )
                        raw_boards = [raw_boards[int(i)] for i in chosen]
                        actions = [actions[int(i)] for i in chosen]
                        wdls = [wdls[int(i)] for i in chosen]

                    if cfg.max_positions is not None:
                        remaining_budget = cfg.max_positions - total_positions
                        if remaining_budget <= 0:
                            stop_requested = True
                            break
                        if len(actions) > remaining_budget:
                            raw_boards = raw_boards[:remaining_budget]
                            actions = actions[:remaining_budget]
                            wdls = wdls[:remaining_budget]

                    game_id = extract_game_id(game.headers)
                    split = assign_game_split(game_id)
                    packed = pack_board_tensors(raw_boards)
                    writers[split].add_game_samples(packed, actions, wdls)

                    games_accepted += 1
                    total_positions += len(actions)

                    if (
                        cfg.max_positions is not None
                        and total_positions >= cfg.max_positions
                    ):
                        stop_requested = True
                        break
                    if cfg.max_games is not None and games_accepted >= cfg.max_games:
                        stop_requested = True
                        break
        completed = True
    finally:
        for writer in writers.values():
            writer.flush()
        manifest = write_manifest(complete=completed)
    return manifest


class PackedChessDataset:
    """Memory-mapped dataset over packed 137-byte board shards with batched unpacking.

    Implements PyTorch's map-style dataset protocol (``__len__``, ``__getitem__``,
    and vectorized ``__getitems__``) while keeping ``torch`` imported lazily.
    """

    def __init__(self, dataset_dir: str | Path, split: str = "train") -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

        self.dataset_dir = Path(dataset_dir)
        self.split = split
        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

        self.manifest: dict[str, Any] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        enc_ver = self.manifest.get("encoding_version")
        if enc_ver != ENCODING_VERSION:
            raise ValueError(
                f"Incompatible dataset encoding_version={enc_ver!r}; "
                f"expected {ENCODING_VERSION}"
            )

        split_info = self.manifest.get("splits", {}).get(split)
        if split_info is None:
            raise ValueError(f"Split {split!r} missing from {manifest_path}")

        self._board_shards: list[np.ndarray] = []
        self._action_shards: list[np.ndarray] = []
        self._wdl_shards: list[np.ndarray] = []
        starts: list[int] = []
        ends: list[int] = []
        offset = 0

        for shard_entry in split_info.get("shards", []):
            b_arr = np.load(self.dataset_dir / shard_entry["boards"], mmap_mode="r")
            a_arr = np.load(self.dataset_dir / shard_entry["actions"], mmap_mode="r")
            w_arr = np.load(self.dataset_dir / shard_entry["wdl"], mmap_mode="r")

            n = int(b_arr.shape[0])
            if b_arr.shape != (n, PACKED_BOARD_BYTES):
                raise ValueError(
                    f"Invalid board shard shape {b_arr.shape} in {shard_entry['boards']}"
                )
            if a_arr.shape != (n,) or w_arr.shape != (n,):
                raise ValueError(
                    f"Mismatched action/wdl shard lengths in {shard_entry}"
                )

            if n > 0:
                self._board_shards.append(b_arr)
                self._action_shards.append(a_arr)
                self._wdl_shards.append(w_arr)
                starts.append(offset)
                offset += n
                ends.append(offset)

        self._shard_starts = np.asarray(starts, dtype=np.int64)
        self._shard_ends = np.asarray(ends, dtype=np.int64)
        self._length = offset

    def __len__(self) -> int:
        return self._length

    def _slice_packed(
        self, indices: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"Expected 1D indices, got shape {idx.shape}")
        if idx.size == 0:
            return (
                np.empty((0, PACKED_BOARD_BYTES), dtype=np.uint8),
                np.empty((0,), dtype=np.int16),
                np.empty((0,), dtype=np.uint8),
            )

        idx = np.where(idx < 0, idx + self._length, idx)
        if np.any((idx < 0) | (idx >= self._length)):
            raise IndexError(
                f"Dataset index out of range for split {self.split!r} of size {self._length}"
            )

        if len(self._board_shards) == 1:
            return (
                np.asarray(self._board_shards[0][idx], dtype=np.uint8),
                np.asarray(self._action_shards[0][idx], dtype=np.int16),
                np.asarray(self._wdl_shards[0][idx], dtype=np.uint8),
            )

        batch_size = idx.shape[0]
        packed_boards = np.empty((batch_size, PACKED_BOARD_BYTES), dtype=np.uint8)
        actions = np.empty((batch_size,), dtype=np.int16)
        wdls = np.empty((batch_size,), dtype=np.uint8)

        shard_ids = np.searchsorted(self._shard_ends, idx, side="right")
        for sid in np.unique(shard_ids):
            sid_int = int(sid)
            mask = shard_ids == sid_int
            local_idx = idx[mask] - self._shard_starts[sid_int]
            packed_boards[mask] = self._board_shards[sid_int][local_idx]
            actions[mask] = self._action_shards[sid_int][local_idx]
            wdls[mask] = self._wdl_shards[sid_int][local_idx]

        return packed_boards, actions, wdls

    def get_batch_tensors(
        self, indices: Sequence[int] | np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fetch and vector-unpack a batch of indices into PyTorch tensors in one call."""
        import torch

        packed_boards, actions, wdls = self._slice_packed(indices)
        boards_np = unpack_board_tensors(packed_boards)
        boards_t = torch.from_numpy(boards_np)
        actions_t = torch.from_numpy(actions.astype(np.int64, copy=False))
        wdls_t = torch.from_numpy(wdls.astype(np.int64, copy=False))
        return boards_t, actions_t, wdls_t

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        boards_t, actions_t, wdls_t = self.get_batch_tensors([int(index)])
        return boards_t[0], actions_t[0], wdls_t[0]

    def __getitems__(
        self, indices: Sequence[int]
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        boards_t, actions_t, wdls_t = self.get_batch_tensors(indices)
        return list(zip(boards_t, actions_t, wdls_t))

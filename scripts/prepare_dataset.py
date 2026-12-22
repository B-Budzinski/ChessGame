#!/usr/bin/env python3
"""CLI entry point for streaming Lichess `.pgn` / `.pgn.zst` archives into `.npy` shards."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.dataset import DatasetFilterConfig, prepare_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stream local or HTTP(S) Lichess .pgn / .pgn.zst archives, filter human "
            "games by Elo and clock quality, and write leak-free memory-mapped shards."
        )
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        help="Local path or HTTP(S) URL to a .pgn or .pgn.zst archive (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target dataset directory for train/val/test shards and manifest.json.",
    )
    parser.add_argument(
        "--min-elo",
        type=int,
        default=1000,
        help="Minimum WhiteElo and BlackElo to retain (default: 1000).",
    )
    parser.add_argument(
        "--max-elo",
        type=int,
        default=1500,
        help="Maximum WhiteElo and BlackElo to retain (default: 1500).",
    )
    parser.add_argument(
        "--min-base-seconds",
        type=int,
        default=300,
        help="Minimum TimeControl base clock in seconds (default: 300).",
    )
    parser.add_argument(
        "--min-game-plies",
        type=int,
        default=10,
        help="Minimum total plies required for an eligible game (default: 10).",
    )
    parser.add_argument(
        "--skip-opening-plies",
        type=int,
        default=4,
        help="Number of initial plies per game to skip (default: 4).",
    )
    parser.add_argument(
        "--min-remaining-clk",
        type=float,
        default=15.0,
        help="Minimum remaining clock in seconds when [%%clk] annotations exist (default: 15.0).",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Optional cap on total emitted positions across splits (default: unlimited).",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional cap on total accepted games (default: unlimited).",
    )
    parser.add_argument(
        "--max-positions-per-game",
        type=int,
        default=None,
        help="Optional maximum positions subsampled per accepted game (default: unlimited).",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=250_000,
        help="Maximum samples per .npy shard file (default: 250000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for optional per-game subsampling (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    max_positions = (
        None if args.max_positions in (None, 0) else int(args.max_positions)
    )
    max_games = None if args.max_games in (None, 0) else int(args.max_games)
    max_per_game = (
        None
        if args.max_positions_per_game in (None, 0)
        else int(args.max_positions_per_game)
    )

    config = DatasetFilterConfig(
        min_elo=args.min_elo,
        max_elo=args.max_elo,
        min_base_seconds=args.min_base_seconds,
        min_game_plies=args.min_game_plies,
        skip_opening_plies=args.skip_opening_plies,
        min_remaining_clk=args.min_remaining_clk,
        max_positions=max_positions,
        max_games=max_games,
        max_positions_per_game=max_per_game,
        shard_size=args.shard_size,
        seed=args.seed,
    )
    try:
        manifest = prepare_dataset(
            inputs=args.inputs,
            output_dir=args.output_dir,
            config=config,
        )
    except OSError as exc:  # Includes PgnSourceError.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = {
        "output_dir": str(args.output_dir),
        "stats": manifest["stats"],
        "splits": {
            split: {
                "num_games": info["num_games"],
                "num_positions": info["num_positions"],
                "num_shards": len(info["shards"]),
            }
            for split, info in manifest["splits"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

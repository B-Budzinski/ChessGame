#!/usr/bin/env python3
"""CLI entry point for held-out metrics and arena matches of a trained checkpoint."""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tqdm import tqdm

from src.ai.arena import (
    DEFAULT_MAX_PLIES,
    OPENING_BOOK,
    ArenaOpponent,
    CheckpointOpponent,
    EngineUnavailableError,
    GameRecord,
    GreedyMaterialOpponent,
    RandomOpponent,
    UCIEngineOpponent,
    play_match,
    summarize_match,
    write_pgn,
)
from src.ai.dataset import PackedChessDataset
from src.ai.eval_metrics import evaluate_dataset
from src.ai.model import TorchPolicyValuePredictor
from src.ai.trainer import select_device

OPPONENTS = ("random", "greedy-material", "checkpoint", "uci")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a checkpoint: human move matching and outcome calibration on the test "
            "split (--dataset-dir), playing strength in a match (--opponent), or both."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--output-json", type=Path, help="Write all metrics to this JSON file.")

    data = parser.add_argument_group("test-split evaluation")
    data.add_argument("--dataset-dir", type=Path, help="Directory holding manifest.json.")
    data.add_argument(
        "--max-samples",
        type=int,
        default=100_000,
        help="Random test positions to score; 0 scores all of them (default: 100000).",
    )
    data.add_argument(
        "--batch-size", type=int, default=1024, help="Positions per batch (default: 1024)."
    )
    data.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Device for test-split evaluation; matches always use the CPU (default: auto).",
    )

    match = parser.add_argument_group("arena match")
    match.add_argument("--opponent", choices=OPPONENTS, help="Play a match against this opponent.")
    match.add_argument(
        "--num-games",
        type=int,
        default=2 * len(OPENING_BOOK),
        help="Even number of games; each opening is played with both colors (default: 50).",
    )
    match.add_argument(
        "--max-plies",
        type=int,
        default=DEFAULT_MAX_PLIES,
        help="Adjudicate a draw after this many plies (default: 300).",
    )
    match.add_argument(
        "--temperature", type=float, default=0.5, help="Move sampling temperature (default: 0.5)."
    )
    match.add_argument(
        "--top-p", type=float, default=0.95, help="Nucleus sampling threshold (default: 0.95)."
    )
    match.add_argument("--output-pgn", type=Path, help="Write the played games to this PGN file.")
    match.add_argument(
        "--opponent-elo",
        type=float,
        help="Known opponent rating, to report an absolute rating (default: --uci-elo).",
    )
    match.add_argument(
        "--opponent-checkpoint", type=Path, help="Checkpoint for --opponent checkpoint."
    )
    match.add_argument(
        "--opponent-temperature",
        type=float,
        help="Temperature for --opponent checkpoint (default: --temperature).",
    )
    match.add_argument(
        "--uci-engine",
        default="stockfish",
        help="Engine name on PATH, or path, for --opponent uci (default: stockfish).",
    )
    match.add_argument(
        "--uci-elo", type=int, help="Limit the engine to this Elo; Stockfish accepts 1320-3190."
    )
    match.add_argument(
        "--uci-move-time", type=float, default=0.05, help="Seconds per engine move (default: 0.05)."
    )
    match.add_argument(
        "--uci-nodes", type=int, help="Limit the engine by nodes per move instead of time."
    )
    return parser


def _build_opponent(args: argparse.Namespace) -> ArenaOpponent:
    if args.opponent == "random":
        return RandomOpponent()
    if args.opponent == "greedy-material":
        return GreedyMaterialOpponent()
    if args.opponent == "checkpoint":
        temperature = args.opponent_temperature
        return CheckpointOpponent.from_checkpoint(
            args.opponent_checkpoint,
            temperature=args.temperature if temperature is None else temperature,
            top_p=args.top_p,
        )
    return UCIEngineOpponent(
        args.uci_engine, elo=args.uci_elo, nodes=args.uci_nodes, move_time=args.uci_move_time
    )


def _run_match(args: argparse.Namespace, opponent: ArenaOpponent) -> dict[str, Any]:
    model = CheckpointOpponent.from_checkpoint(
        args.checkpoint, temperature=args.temperature, top_p=args.top_p
    )
    with tqdm(total=args.num_games, unit="game", disable=not sys.stderr.isatty()) as progress:

        def advance(_: GameRecord) -> None:
            progress.update()

        records = play_match(
            model,
            opponent,
            num_games=args.num_games,
            max_plies=args.max_plies,
            seed=args.seed,
            on_game=advance,
        )
    if args.output_pgn:
        write_pgn(records, args.output_pgn)

    opponent_elo = args.opponent_elo
    # A node limit changes the engine's strength, so its Elo setting no longer anchors it.
    if opponent_elo is None and args.opponent == "uci" and args.uci_nodes is None:
        opponent_elo = args.uci_elo
    return {
        "model": model.name,
        "opponent": opponent.name,
        "seed": args.seed,
        "max_plies": args.max_plies,
        **summarize_match(records, opponent_elo),
    }


def _format_dataset(metrics: dict[str, Any]) -> str:
    overall = metrics["overall"]
    lines = [
        f"Test split: {overall['positions']:,} of {metrics['split_positions']:,} positions",
        f"{'phase':<12}{'positions':>10}{'top-1':>8}{'top-3':>8}{'top-5':>8}"
        f"{'NLL':>8}{'WDL acc':>9}{'Brier':>8}",
    ]
    for name, row in (("overall", overall), *metrics["phases"].items()):
        line = f"{name:<12}{row['positions']:>10,}"
        if row["positions"]:
            line += "".join(f"{row[key]:>8.1%}" for key in ("top1", "top3", "top5"))
            line += f"{row['policy_nll']:>8.3f}{row['wdl_accuracy']:>9.1%}{row['wdl_brier']:>8.3f}"
        lines.append(line)
    return "\n".join(lines)


def _format_interval(interval: Sequence[float], capped: Sequence[bool], sign: str) -> str:
    low, high = (format(value, f"{sign}.0f") for value in interval)
    return f"{low}{' or less' if capped[0] else ''} to {high}{' or more' if capped[1] else ''}"


def _format_match(match: dict[str, Any]) -> str:
    capped = match["elo_ci_95_capped"]
    endings = ", ".join(f"{name} {count}" for name, count in match["terminations"].items())
    lines = [
        f"Match: {match['model']} vs {match['opponent']}",
        f"  games        {match['games']}  "
        f"(+{match['wins']} ={match['draws']} -{match['losses']})",
        f"  score        {match['score_pct']:.1f}%",
        f"  Elo diff     {match['elo_diff']:+.0f}  "
        f"(95%: {_format_interval(match['elo_ci_95'], capped, '+')})",
    ]
    if match["model_elo"] is not None:
        lines.append(
            f"  model Elo    {match['model_elo']:.0f}  "
            f"(95%: {_format_interval(match['model_elo_ci_95'], capped, '')})"
        )
    lines.append(f"  endings      {endings}")
    if match["distinct_games"] < match["games"]:
        lines.append(
            f"  WARNING: only {match['distinct_games']} of {match['games']} games are distinct, "
            "so the interval is too narrow"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (args.dataset_dir or args.opponent):
        parser.error("nothing to do: pass --dataset-dir, --opponent, or both")
    if args.output_pgn and not args.opponent:
        parser.error("--output-pgn requires --opponent")
    if args.opponent == "checkpoint" and not args.opponent_checkpoint:
        parser.error("--opponent checkpoint requires --opponent-checkpoint")
    if args.num_games < 2 or args.num_games % 2:
        parser.error("--num-games must be a positive even number")
    for path in (args.output_json, args.output_pgn):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"checkpoint": str(args.checkpoint)}
    # The opponent is set up first, so a missing engine is reported before any long work.
    try:
        opponent = _build_opponent(args) if args.opponent else None
    except EngineUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    with closing(opponent) if opponent else nullcontext():
        if args.dataset_dir:
            device = str(select_device(args.device))
            report["dataset"] = evaluate_dataset(
                TorchPolicyValuePredictor.from_checkpoint(args.checkpoint, device=device),
                PackedChessDataset(args.dataset_dir, "test"),
                max_samples=args.max_samples,
                batch_size=args.batch_size,
                seed=args.seed,
                show_progress=sys.stderr.isatty(),
            )
            print(_format_dataset(report["dataset"]))
        if opponent:
            report["match"] = _run_match(args, opponent)
            print(_format_match(report["match"]))

    if args.output_json:
        text = json.dumps(report, indent=2, allow_nan=False)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

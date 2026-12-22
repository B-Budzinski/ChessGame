"""Both CLIs end to end: synthetic archive -> shards -> checkpoints -> legal AI move."""
from pathlib import Path
import subprocess
import sys

import pytest

from pgn_helpers import make_game, urls_for_split, write_archive
from src.ai.adapter import ChessAIAdapter
from src.ai.model import TorchPolicyValuePredictor, load_checkpoint
from src.game_engine import GameState

ROOT = Path(__file__).resolve().parent.parent


def run_cli(script: str, *args: object) -> str:
    command = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stderr


def test_archive_to_legal_move(tmp_path):
    urls = urls_for_split("train", 8) + urls_for_split("val", 2)
    games = [make_game(url, plies=30, seed=i) for i, url in enumerate(urls)]
    archive = write_archive(tmp_path / "games.pgn.zst", games, frames=3)
    data, output = tmp_path / "data", tmp_path / "model"

    run_cli("prepare_dataset.py", "--input", archive, "--output-dir", data)
    train_args = ["--dataset-dir", data, "--output-dir", output, "--device", "cpu"]
    train_args += ["--batch-size", 64]
    run_cli("train.py", *train_args, "--epochs", 3, "--channels", 16, "--blocks", 2)
    assert load_checkpoint(output / "last.pt")["epoch"] == 3

    gs = GameState()
    predictor = TorchPolicyValuePredictor.from_checkpoint(output / "best.pt")
    decision = ChessAIAdapter(predictor).select_move(gs)
    assert decision.uci in {move.getChessNotation() for move in gs.get_all_possible_moves()}
    assert decision.wdl_probs.sum() == pytest.approx(1.0)

    run_cli("train.py", *train_args, "--epochs", 4, "--resume", output / "last.pt")
    assert load_checkpoint(output / "last.pt")["epoch"] == 4

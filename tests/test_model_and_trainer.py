import copy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from pgn_helpers import make_game, urls_for_split, write_archive
from src.ai.adapter import ChessAIAdapter, PolicyValuePredictor
from src.ai.board_encoder import ENCODING_VERSION, encode_game_state
from src.ai.dataset import prepare_dataset
from src.ai.model import ChessSEResNet, ModelConfig, TorchPolicyValuePredictor
from src.ai.move_codec import encode_uci_move
from src.ai.trainer import Trainer, TrainerConfig, select_device, warmup_cosine_factor
from src.game_engine import GameState

ROOT = Path(__file__).resolve().parent.parent
TINY = ModelConfig(channels=16, blocks=1, value_channels=4, value_hidden=16)
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("shards")
    urls = urls_for_split("train", 6) + urls_for_split("val", 2)
    games = [
        make_game(url, plies=24, seed=i, Result=("1-0", "0-1", "1/2-1/2")[i % 3])
        for i, url in enumerate(urls)
    ]
    prepare_dataset(write_archive(root / "a.pgn.zst", games), root / "data")
    return root / "data"


def make_trainer(dataset_dir, output_dir, resume_from=None, **config):
    settings = {"epochs": 3, "batch_size": 32, "device": "cpu", **config}
    return Trainer(
        dataset_dir,
        output_dir,
        TrainerConfig(**settings),
        model_config=None if resume_from else TINY,
        resume_from=resume_from,
    )


# --- Model -----------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 5])
def test_default_network_output_shapes(batch):
    model = ChessSEResNet().eval()
    with torch.inference_mode():
        policy, wdl = model(torch.rand(batch, 18, 8, 8))
    assert policy.shape == (batch, 4672)
    assert wdl.shape == (batch, 3)
    assert torch.isfinite(policy).all() and torch.isfinite(wdl).all()


def test_default_parameter_count():
    count = sum(p.numel() for p in ChessSEResNet().parameters())
    assert 1_800_000 < count < 2_500_000


def test_policy_logits_follow_move_codec_layout():
    model = ChessSEResNet(TINY).eval()
    conv = model.policy_head[-1]
    index = encode_uci_move("e2e4")
    plane, square = divmod(index, 64)
    with torch.inference_mode():
        board = torch.rand(1, 18, 8, 8)
        grid = conv(model.policy_head[:-1](model.trunk(board)))
        policy, _ = model(board)
    assert policy[0, index] == grid[0, plane, square // 8, square % 8]


def test_importing_model_module_does_not_import_torch():
    code = (
        "import sys, src.ai.model, src.ai.dataset; "
        "assert not {'torch', 'chess'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


# --- Trainer ---------------------------------------------------------------------------


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device().type == "cpu"
    assert select_device("cpu").type == "cpu"


def test_warmup_then_cosine_schedule():
    factors = [warmup_cosine_factor(step, 100, 10) for step in range(100)]
    assert factors[:10] == pytest.approx([i / 10 for i in range(1, 11)])
    assert all(a >= b for a, b in zip(factors[9:], factors[10:]))
    assert 0.0 < factors[-1] < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_training_reduces_loss_monotonically_and_writes_checkpoints(
    dataset_dir, tmp_path, device
):
    # Full-batch steps on fixed data, so each epoch is one descent step on the same loss.
    trainer = make_trainer(
        dataset_dir, tmp_path, epochs=12, batch_size=1024, learning_rate=3e-3, device=device
    )
    history = trainer.train()

    losses = [m["train_loss"] for m in history]
    assert len(losses) == 12
    assert all(later < earlier for earlier, later in zip(losses, losses[1:])), losses
    for m in history:
        assert m["train_loss"] == pytest.approx(
            m["train_policy_loss"] + 0.5 * m["train_value_loss"]
        )

    last = torch.load(tmp_path / "last.pt", weights_only=True)
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert last["epoch"] == 12
    assert "optimizer_state_dict" in last and "optimizer_state_dict" not in best
    assert best["encoding_version"] == ENCODING_VERSION
    assert ModelConfig(**best["model_config"]) == TINY
    best_epoch = min(history, key=lambda m: m["val_policy_loss"])
    assert best["epoch"] == best_epoch["epoch"]
    assert best["val_metrics"]["policy_loss"] == best_epoch["val_policy_loss"]
    assert set(best["val_metrics"]) == {"policy_loss", "value_loss", "top1", "top3"}


def test_evaluate_matches_direct_computation(dataset_dir, tmp_path):
    trainer = make_trainer(dataset_dir, tmp_path, batch_size=7)
    metrics = trainer.evaluate(trainer.train_data)

    boards, actions, wdl = trainer.train_data.get_batch_tensors(range(len(trainer.train_data)))
    with torch.inference_mode():
        policy, value = trainer.model(boards)
    ranks = (policy > policy.gather(1, actions[:, None])).sum(dim=1)
    loss = torch.nn.functional.cross_entropy
    assert metrics["policy_loss"] == pytest.approx(loss(policy, actions).item(), rel=1e-4)
    assert metrics["value_loss"] == pytest.approx(loss(value, wdl).item(), rel=1e-4)
    assert metrics["top1"] == pytest.approx((ranks < 1).float().mean().item())
    assert metrics["top3"] == pytest.approx((ranks < 3).float().mean().item())


def test_evaluate_reports_accuracy_by_rank_of_the_human_move(dataset_dir, tmp_path):
    trainer = make_trainer(dataset_dir, tmp_path, batch_size=7)
    data = trainer.train_data
    _, actions, _ = data.get_batch_tensors(range(len(data)))
    # Per ten positions the human move is ranked first 3 times, second 2, third 1, fourth 4.
    ranks = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3]).repeat(len(data) // 10)
    assert len(ranks) == len(data)
    logits = torch.zeros(len(data), 4672)
    for row, (action, rank) in enumerate(zip(actions.tolist(), ranks.tolist())):
        logits[row, action] = 1.0
        better = [(action + offset) % 4672 for offset in range(1, rank + 1)]
        logits[row, better] = torch.arange(2.0, 2.0 + rank)

    class FixedPredictions(torch.nn.Module):
        row = 0

        def forward(self, boards):
            start, self.row = self.row, self.row + len(boards)
            return logits[start : self.row], torch.zeros(len(boards), 3)

    trainer.model = FixedPredictions()
    metrics = trainer.evaluate(data)
    assert metrics["top1"] == pytest.approx(0.3)
    assert metrics["top3"] == pytest.approx(0.6)


def test_best_checkpoint_changes_only_when_validation_policy_loss_improves(
    dataset_dir, tmp_path, monkeypatch
):
    trainer = make_trainer(dataset_dir, tmp_path, epochs=5)
    policy_losses = iter([3.0, 2.0, 2.5, 2.0, 1.0])
    best_epochs = []

    def fake_evaluate(dataset):
        if trainer.epoch:  # best.pt as left by the previous epoch.
            best_epochs.append(torch.load(tmp_path / "best.pt", weights_only=True)["epoch"])
        # The other metrics keep improving, so only policy_loss can explain the choice.
        return {
            "policy_loss": next(policy_losses),
            "value_loss": 1.0 / (trainer.epoch + 1),
            "top1": trainer.epoch / 10,
            "top3": trainer.epoch / 10,
        }

    monkeypatch.setattr(trainer, "evaluate", fake_evaluate)
    trainer.train()
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert [*best_epochs, best["epoch"]] == [1, 2, 2, 2, 5]
    assert best["val_metrics"]["policy_loss"] == 1.0


def test_training_step_follows_the_joint_policy_and_outcome_loss(dataset_dir, tmp_path):
    trainer = make_trainer(
        dataset_dir, tmp_path, epochs=1, batch_size=1024, value_weight=0.3, grad_clip_norm=1e9
    )
    reference = copy.deepcopy(trainer.model).train()
    trainer.train()  # One full-batch step, whose gradients stay on the model.

    boards, actions, wdl = trainer.train_data.get_batch_tensors(range(len(trainer.train_data)))
    policy_logits, wdl_logits = reference(boards)
    cross_entropy = torch.nn.functional.cross_entropy
    (cross_entropy(policy_logits, actions) + 0.3 * cross_entropy(wdl_logits, wdl)).backward()
    for (name, got), expected in zip(trainer.model.named_parameters(), reference.parameters()):
        assert got.grad is not None, f"{name} is not trained"
        torch.testing.assert_close(got.grad, expected.grad, rtol=1e-3, atol=1e-5)


def test_resumed_run_matches_uninterrupted_run(dataset_dir, tmp_path, monkeypatch):
    make_trainer(dataset_dir, tmp_path / "full", epochs=4).train()

    interrupted = make_trainer(dataset_dir, tmp_path / "cut", epochs=4)
    real_epoch = interrupted._train_epoch

    def stop_after_two():
        if interrupted.epoch == 2:
            raise KeyboardInterrupt
        return real_epoch()

    monkeypatch.setattr(interrupted, "_train_epoch", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        interrupted.train()
    resumed = make_trainer(
        dataset_dir, tmp_path / "cut", epochs=4, resume_from=tmp_path / "cut/last.pt"
    )
    assert len(resumed.train()) == 2

    full, cut = (
        torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("full", "cut")
    )
    assert full["best_val_policy_loss"] == cut["best_val_policy_loss"]
    for key, value in full["state_dict"].items():
        torch.testing.assert_close(cut["state_dict"][key], value)


def test_resume_requires_optimizer_state(dataset_dir, tmp_path):
    make_trainer(dataset_dir, tmp_path, epochs=1).train()
    with pytest.raises(ValueError, match="last.pt"):
        make_trainer(dataset_dir, tmp_path, resume_from=tmp_path / "best.pt")


def test_empty_validation_split_is_reported(tmp_path):
    archive = write_archive(tmp_path / "a.pgn", [make_game(urls_for_split("train", 1)[0])])
    prepare_dataset(archive, tmp_path / "data")
    with pytest.raises(ValueError, match="'val'"):
        make_trainer(tmp_path / "data", tmp_path / "out")


# --- Predictor -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(dataset_dir, tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("checkpoint")
    make_trainer(dataset_dir, output_dir, epochs=1).train()
    return output_dir / "best.pt"


@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_predictor_drives_adapter(checkpoint, device):
    predictor = TorchPolicyValuePredictor.from_checkpoint(checkpoint, device=device)
    assert isinstance(predictor, PolicyValuePredictor)

    gs = GameState()
    policy, wdl = predictor.predict(encode_game_state(gs))
    assert policy.shape == (4672,) and np.isfinite(policy).all()
    assert wdl.shape == (3,) and wdl.sum() == pytest.approx(1.0) and (wdl >= 0).all()

    adapter = ChessAIAdapter(predictor, rng=np.random.default_rng(0))
    for _ in range(6):  # Both colors to move.
        decision = adapter.select_move(gs)
        assert decision.uci in {m.getChessNotation() for m in gs.get_all_possible_moves()}
        assert decision.wdl_probs.sum() == pytest.approx(1.0)
        gs.makeMove(decision.move)


def test_checkpoint_restores_trained_weights(checkpoint):
    predictor = TorchPolicyValuePredictor.from_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)["state_dict"]
    for key, value in predictor.model.state_dict().items():
        assert torch.equal(value, saved[key])


@pytest.mark.parametrize("key", ["encoding_version", "schema_version"])
def test_incompatible_checkpoint_is_rejected(checkpoint, tmp_path, key):
    data = torch.load(checkpoint, weights_only=True)
    data[key] = 99
    torch.save(data, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match=key):
        TorchPolicyValuePredictor.from_checkpoint(tmp_path / "bad.pt")


def test_predictor_rejects_wrong_board_shape(checkpoint):
    with pytest.raises(ValueError, match="shape"):
        TorchPolicyValuePredictor.from_checkpoint(checkpoint).predict(np.zeros((8, 8)))

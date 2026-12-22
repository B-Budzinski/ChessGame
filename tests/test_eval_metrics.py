import json
import random

import chess
import numpy as np
import pytest
import torch

from src.ai.board_encoder import ENCODING_VERSION, pack_board_tensors
from src.ai.dataset import PackedChessDataset
from src.ai.eval_metrics import (
    PHASES,
    boards_from_tensors,
    classify_phases,
    evaluate_dataset,
    masked_policy_scores,
    wdl_scores,
)
from src.ai.model import ChessSEResNet, ModelConfig, TorchPolicyValuePredictor
from src.ai.move_codec import VOCAB_SIZE, build_legal_move_mask, encode_uci_move
from src.ai.offline_chess import (
    build_chess_legal_mask,
    decode_chess_move_index,
    encode_chess_board,
)
from src.game_engine import GameState

OPENING = chess.STARTING_FEN
MIDDLEGAME = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R {} KQkq - 7 12"
ENDGAME = "8/5pk1/6p1/3r4/8/2R3P1/5PK1/8 {} - - 12 40"
TINY = ModelConfig(channels=16, blocks=1, value_channels=4, value_hidden=16)

# (FEN, moves that must be legal, moves that must not be), in real board coordinates.
SPECIAL_MOVES = [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1g1", "e1c1"], []),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ["e8g8", "e8c8"], []),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQq - 0 1", ["e8c8"], ["e8g8"]),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQk - 0 1", ["e8g8"], ["e8c8"]),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", ["e5d6"], ["e5f6"]),
    ("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 2", ["e4d3"], ["e4f3"]),
    ("3r4/4P1k1/8/8/8/8/8/4K3 w - - 0 1", ["e7e8q", "e7e8n", "e7d8q", "e7d8r"], ["e7f8q"]),
    ("4k3/8/8/8/8/8/4p1K1/3R4 b - - 0 1", ["e2e1q", "e2e1n", "e2d1q", "e2d1b"], ["e2f1q"]),
]


def write_test_shard(root, samples):
    """Write ``(board, uci, wdl)`` samples as a one-shard ``test`` split."""
    packed = pack_board_tensors([encode_chess_board(board) for board, _, _ in samples])
    actions = [encode_uci_move(uci, white_to_move=board.turn) for board, uci, _ in samples]
    np.save(root / "boards.npy", packed)
    np.save(root / "actions.npy", np.array(actions, dtype=np.int16))
    np.save(root / "wdl.npy", np.array([wdl for *_, wdl in samples], dtype=np.uint8))
    shard = {"boards": "boards.npy", "actions": "actions.npy", "wdl": "wdl.npy"}
    manifest = {"encoding_version": ENCODING_VERSION, "splits": {"test": {"shards": [shard]}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return PackedChessDataset(root, "test")


def mixed_samples(per_phase=6):
    rng = random.Random(3)
    samples = []
    for template in (OPENING, MIDDLEGAME, ENDGAME):
        for i in range(per_phase):
            board = chess.Board(template.format("wb"[i % 2]))
            samples.append((board, rng.choice(list(board.legal_moves)).uci(), i % 3))
    return samples


def tiny_predictor():
    torch.manual_seed(0)
    return TorchPolicyValuePredictor(ChessSEResNet(TINY))


# --- Board reconstruction --------------------------------------------------------------


@pytest.mark.parametrize("fen, legal, illegal", SPECIAL_MOVES)
def test_special_moves_keep_their_action_indices(fen, legal, illegal):
    source = chess.Board(fen)
    (board,) = boards_from_tensors(encode_chess_board(source)[None])
    mask = build_chess_legal_mask(board)

    assert board.turn == chess.WHITE and board.is_valid()
    assert all(mask[encode_uci_move(uci, source.turn)] for uci in legal)
    assert not any(mask[encode_uci_move(uci, source.turn)] for uci in illegal)
    np.testing.assert_array_equal(mask, build_chess_legal_mask(source))
    np.testing.assert_array_equal(mask, build_legal_move_mask(GameState.from_fen(fen)))


def test_rebuilt_boards_match_sources_over_random_games():
    rng = random.Random(11)
    sources = []
    for _ in range(12):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 120:
            sources.append(board.copy(stack=False))
            board.push(rng.choice(list(board.legal_moves)))
    tensors = np.stack([encode_chess_board(board) for board in sources])

    for source, tensor, rebuilt in zip(sources, tensors, boards_from_tensors(tensors)):
        expected = source if source.turn == chess.WHITE else source.mirror()
        assert rebuilt.board_fen() == expected.board_fen()
        assert rebuilt.castling_rights == expected.castling_rights
        np.testing.assert_array_equal(encode_chess_board(rebuilt), tensor)
        np.testing.assert_array_equal(
            build_chess_legal_mask(rebuilt), build_chess_legal_mask(source)
        )


# --- Phases ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fen, phase",
    [
        (OPENING, "opening"),
        # 30 pieces, but only three minor pieces are still at home.
        ("r2qkb1r/pppb1ppp/2np1n2/4p3/4P3/2NPBN2/PPP1BPPP/R2QK2R w KQkq - 0 1", "middlegame"),
        (MIDDLEGAME.format("w"), "middlegame"),
        # Seven major/minor pieces, then six.
        ("rn2k3/pppppppp/8/8/8/8/PPPPPPPP/RNBQK2R w - - 0 1", "middlegame"),
        ("rn2k3/pppppppp/8/8/8/8/PPPPPPPP/RNB1K3 w - - 0 1", "endgame"),
        (ENDGAME.format("w"), "endgame"),
    ],
)
def test_phase_classification_is_color_independent(fen, phase):
    board = chess.Board(fen)
    tensors = np.stack([encode_chess_board(board), encode_chess_board(board.mirror())])
    assert [PHASES[i] for i in classify_phases(tensors)] == [phase, phase]


# --- Scores ----------------------------------------------------------------------------


def test_illegal_favourites_are_masked_out():
    board = chess.Board()
    mask = build_chess_legal_mask(board)
    played = encode_uci_move("e2e4")
    logits = np.zeros(VOCAB_SIZE)
    logits[encode_uci_move("e2e5")] = 50.0  # An illegal favourite.
    logits[played] = 2.0
    assert logits.argmax() != played

    ranks, nll = masked_policy_scores(logits[None], mask[None], [played])
    assert ranks[0] == 0
    assert nll[0] == pytest.approx(np.log(np.exp(2.0) + 19) - 2.0)


def test_equal_logits_rank_by_index_and_cost_log_of_move_count():
    mask = build_chess_legal_mask(chess.Board())
    legal = np.flatnonzero(mask)
    ranks, nll = masked_policy_scores(
        np.zeros((20, VOCAB_SIZE)), np.repeat(mask[None], 20, axis=0), legal
    )
    assert ranks.tolist() == list(range(20))
    assert nll == pytest.approx(np.full(20, np.log(20)))


def test_top_k_counts_exactly_the_first_k_ranks(tmp_path):
    board = chess.Board()
    legal = np.flatnonzero(build_chess_legal_mask(board))[:6]
    # One sample per rank 1 to 6, for a model that prefers the legal moves in this order.
    samples = [(board, decode_chess_move_index(int(index), board), 1) for index in legal]
    dataset = write_test_shard(tmp_path, samples)

    class FixedRanking:
        device = "cpu"

        def model(self, boards):
            policy = torch.full((len(boards), VOCAB_SIZE), -10.0)
            policy[:, torch.from_numpy(legal)] = torch.arange(6.0, 0.0, -1.0)
            return policy, torch.zeros(len(boards), 3)

    overall = evaluate_dataset(FixedRanking(), dataset)["overall"]
    assert overall["top1"] == pytest.approx(1 / 6)
    assert overall["top3"] == pytest.approx(3 / 6)
    assert overall["top5"] == pytest.approx(5 / 6)


def test_unusable_policy_inputs_are_rejected():
    mask = build_chess_legal_mask(chess.Board())[None]
    with pytest.raises(ValueError, match="illegal"):
        masked_policy_scores(np.zeros((1, VOCAB_SIZE)), mask, [encode_uci_move("e2e5")])
    with pytest.raises(ValueError, match="finite"):
        masked_policy_scores(np.full((1, VOCAB_SIZE), np.nan), mask, [encode_uci_move("e2e4")])


def test_brier_score_spans_zero_to_two():
    probs = [[0, 0, 1], [1, 0, 0], [1 / 3, 1 / 3, 1 / 3]]
    correct, brier = wdl_scores(probs, [2, 2, 1])
    assert correct.tolist() == [True, False, False]
    assert brier == pytest.approx([0.0, 2.0, 2 / 3])


# --- Dataset evaluation ----------------------------------------------------------------


def test_reports_finite_overall_and_per_phase_metrics(tmp_path):
    dataset = write_test_shard(tmp_path, mixed_samples())
    metrics = evaluate_dataset(tiny_predictor(), dataset, batch_size=5)

    rows = [metrics["overall"], *metrics["phases"].values()]
    assert [row["positions"] for row in rows] == [18, 6, 6, 6]
    for row in rows:
        assert 0.0 <= row["top1"] <= row["top3"] <= row["top5"] <= 1.0
        assert 0.0 < row["policy_nll"] < np.inf
        assert 0.0 <= row["wdl_accuracy"] <= 1.0
        assert 0.0 <= row["wdl_brier"] <= 2.0
    for key in ("top1", "top3", "top5", "policy_nll", "wdl_accuracy", "wdl_brier"):
        assert metrics["overall"][key] == pytest.approx(np.mean([r[key] for r in rows[1:]]))


def test_perfect_model_scores_perfectly(tmp_path):
    samples = mixed_samples()
    dataset = write_test_shard(tmp_path, samples)
    answers = [(encode_uci_move(uci, b.turn), wdl) for b, uci, wdl in samples]

    class Oracle:
        device = "cpu"

        def __init__(self):
            self.remaining = iter(answers)

        def model(self, boards):
            policy, wdl = torch.zeros(len(boards), VOCAB_SIZE), torch.zeros(len(boards), 3)
            for row, (action, outcome) in zip(range(len(boards)), self.remaining):
                policy[row, action] = wdl[row, outcome] = 60.0
            return policy, wdl

    overall = evaluate_dataset(Oracle(), dataset, batch_size=18)["overall"]
    assert (overall["top1"], overall["wdl_accuracy"]) == (1.0, 1.0)
    assert overall["policy_nll"] == pytest.approx(0.0, abs=1e-6)
    assert overall["wdl_brier"] == pytest.approx(0.0, abs=1e-6)


def test_sample_cap_is_seeded_and_batch_size_does_not_matter(tmp_path):
    dataset = write_test_shard(tmp_path, mixed_samples())
    predictor = tiny_predictor()

    def run(**kwargs):
        overall = evaluate_dataset(predictor, dataset, **kwargs)["overall"]
        return pytest.approx(overall, rel=1e-5)

    assert run(max_samples=7, seed=1).expected["positions"] == 7
    assert run(max_samples=7, seed=1).expected == run(max_samples=7, seed=1)
    assert run(max_samples=7, seed=1).expected != run(max_samples=7, seed=2)
    assert run(max_samples=0).expected["positions"] == 18
    assert run(max_samples=0, batch_size=1).expected == run(max_samples=0, batch_size=18)


@pytest.mark.parametrize("white", [True, False])
def test_search_ranks_moves_by_visits(tmp_path, white):
    """The policy prefers a move that loses the queen; the search ranks winning one first."""
    fen = "3q3k/6pp/8/8/8/8/6PP/3Q3K w - - 0 1"
    board = chess.Board(fen) if white else chess.Board(fen).mirror()
    capture = "d1d8" if white else "d8d1"
    dataset = write_test_shard(tmp_path, [(board, capture, 2)])

    class Greedy:
        device = "cpu"

        def model(self, boards):
            policy = torch.zeros(len(boards), VOCAB_SIZE)
            policy[:, encode_uci_move("d1d2")] = 1.0
            lead = boards[:, 4].sum(dim=(1, 2)) - boards[:, 10].sum(dim=(1, 2))
            return policy, torch.stack([-9 * lead, 0 * lead, 9 * lead], dim=1)

        def predict(self, tensor):
            policy, wdl = self.model(torch.from_numpy(tensor[None]))
            return policy[0].numpy(), torch.softmax(wdl[0], dim=0).numpy()

    plain = evaluate_dataset(Greedy(), dataset)["overall"]
    searched = evaluate_dataset(Greedy(), dataset, simulations=60)["overall"]
    assert (plain["top1"], searched["top1"]) == (0.0, 1.0)
    assert searched["policy_nll"] == plain["policy_nll"]


def test_missing_phase_is_none_and_empty_split_is_an_error(tmp_path):
    board = chess.Board()
    dataset = write_test_shard(tmp_path, [(board, "e2e4", 2)])
    phases = evaluate_dataset(tiny_predictor(), dataset)["phases"]
    assert phases["endgame"]["positions"] == 0
    assert phases["endgame"]["top1"] is None

    manifest = {"encoding_version": ENCODING_VERSION, "splits": {"test": {"shards": []}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no positions"):
        evaluate_dataset(tiny_predictor(), PackedChessDataset(tmp_path, "test"))

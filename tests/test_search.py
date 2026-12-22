"""Tests for the policy/value tree search and its use by ChessAIAdapter."""
import threading
import zlib

import numpy as np
import pytest

from src.ai.adapter import ChessAIAdapter
from src.ai.board_encoder import encode_game_state
from src.ai.move_codec import VOCAB_SIZE, encode_uci_move
from src.ai.search import SearchCancelled
from src.game_engine import GameState

MIDDLEGAME = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 7 12"
EVEN = (0.3, 0.4, 0.3)


class StubPredictor:
    """Same policy and outcome everywhere: ``logits`` for one color, ``replies`` for the other."""

    def __init__(self, logits=None, wdl=EVEN, white=True, replies=None):
        self.logits = np.zeros(VOCAB_SIZE, dtype=np.float32)
        for color, preferred in ((white, logits), (not white, replies)):
            for uci, logit in (preferred or {}).items():
                self.logits[encode_uci_move(uci, white_to_move=color)] = logit
        self.wdl = np.array(wdl, dtype=np.float32)
        self.calls = 0

    def predict(self, board_tensor):
        self.calls += 1
        return self.logits, self.wdl


class MaterialPredictor(StubPredictor):
    """Uniform policy; the side to move wins more often the more queens it is ahead."""

    def predict(self, board_tensor):
        self.calls += 1
        lead = np.clip(board_tensor[4].sum() - board_tensor[10].sum(), -1, 1)
        return self.logits, np.array([0.4 - 0.4 * lead, 0.2, 0.4 + 0.4 * lead])


class NoisyPredictor:
    """Arbitrary but repeatable output for each position."""

    def predict(self, board_tensor):
        rng = np.random.default_rng(zlib.crc32(board_tensor.tobytes()))
        logits = (rng.normal(size=VOCAB_SIZE) * 2).astype(np.float32)
        return logits, rng.dirichlet([1, 1, 1]).astype(np.float32)


def play(gs, *ucis):
    for uci in ucis:
        (move,) = [m for m in gs.get_all_possible_moves() if m.getChessNotation() == uci]
        gs.makeMove(move)
    return gs


def visits(adapter, gs):
    """Visits of each legal move by UCI, plus the search's average outcome."""
    _, result = adapter.search(gs)
    ucis = [move.getChessNotation() for move in gs.get_all_possible_moves()]
    return dict(zip(ucis, result.visits.tolist())), result.wdl


def snapshot(gs):
    return (
        gs.to_fen(),
        list(gs.moveLog),
        dict(gs.positionCounts),
        (gs.in_check, gs.checkmate, gs.stalemate, gs.draw, gs.drawReason),
    )


# --- Search ----------------------------------------------------------------------------


@pytest.mark.parametrize("fen", [MIDDLEGAME, MIDDLEGAME.replace(" w ", " b ")])
def test_search_respects_its_budget_and_the_game_state(fen):
    gs = GameState.from_fen(fen)
    play(gs, gs.get_all_possible_moves()[0].getChessNotation())
    predictor = StubPredictor()
    before = snapshot(gs)

    decision = ChessAIAdapter(predictor, simulations=50).select_move(gs)

    assert 0 < predictor.calls <= 51
    assert decision.uci in {move.getChessNotation() for move in gs.get_all_possible_moves()}
    assert snapshot(gs) == before


def test_game_state_is_restored_when_the_network_fails():
    class Failing(StubPredictor):
        def predict(self, board_tensor):
            if self.calls == 30:
                raise RuntimeError("boom")
            return super().predict(board_tensor)

    gs = GameState.from_fen(MIDDLEGAME)
    before = snapshot(gs)
    with pytest.raises(RuntimeError, match="boom"):
        ChessAIAdapter(Failing(), simulations=50).select_move(gs)
    assert snapshot(gs) == before


@pytest.mark.parametrize(
    "fen, capture, squander",
    [
        # Taking the queen leads by a queen; every other move leaves the game level.
        ("3q3k/6pp/8/8/8/8/6PP/3Q3K w - - 0 1", "d1d8", "d1d2"),
        ("3q3k/6pp/8/8/8/8/6PP/3Q3K b - - 0 1", "d8d1", "d8d7"),
    ],
)
def test_outcomes_are_seen_from_the_right_side(fen, capture, squander):
    """Both colors take the queen, even though the policy prefers to leave it."""
    gs = GameState.from_fen(fen)
    predictor = MaterialPredictor({squander: 1.0}, white=gs.whiteToMove)
    counts, wdl = visits(ChessAIAdapter(predictor, simulations=100), gs)
    assert max(counts, key=counts.get) == capture
    assert wdl[2] > wdl[0]


@pytest.mark.parametrize("wdl", [(0.1, 0.2, 0.7), (0.7, 0.2, 0.1)])
def test_average_outcome_is_for_the_side_to_move(wdl):
    """One simulation sees only replies, whose outcomes belong to the other player."""
    _, average = visits(ChessAIAdapter(StubPredictor(wdl=wdl), simulations=1), GameState())
    assert average == pytest.approx(wdl[::-1])


def flipped(fen, *ucis):
    """The same position and moves with the colors swapped."""
    ranks, turn, _, _, half, full = fen.split()
    ranks = "/".join(reversed(ranks.swapcase().split("/")))
    fen = f"{ranks} {'b' if turn == 'w' else 'w'} - - {half} {full}"
    return fen, *(uci.translate(str.maketrans("12345678", "87654321")) for uci in ucis)


BACK_RANK = ("6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1", "g8h8")  # Kh8 allows Ra8 mate.


@pytest.mark.parametrize("fen, blunder", [BACK_RANK, flipped(*BACK_RANK)], ids=["black", "white"])
def test_a_favourite_that_allows_mate_is_never_chosen(fen, blunder):
    """The policy strongly prefers the blunder and does not point at the mating reply."""
    gs = GameState.from_fen(fen)
    predictor = StubPredictor({blunder: 3.0}, white=gs.whiteToMove)
    adapter = ChessAIAdapter(predictor, simulations=200)
    indices, result = adapter.search(gs)
    position = indices.index(encode_uci_move(blunder, white_to_move=gs.whiteToMove))

    assert result.lost.tolist() == [i == position for i in range(len(indices))]
    assert result.visits[position] == result.visits.max()  # Visits alone would choose it.
    assert result.ranking[-1] == position
    for temperature in (0.0, 0.5, 5.0):
        for seed in range(8):
            rng = np.random.default_rng(seed)
            assert adapter.select_move(gs, temperature, 1.0, rng).uci != blunder


@pytest.mark.parametrize(
    "fen, blunder, mate",
    [(*BACK_RANK, "a1a8"), flipped(*BACK_RANK, "a1a8")],
    ids=["black", "white"],
)
def test_a_move_found_to_allow_mate_is_not_explored_again(fen, blunder, mate):
    """The policy insists on the blunder, so only the mate rule can turn the search away."""
    gs = GameState.from_fen(fen)
    predictor = StubPredictor({blunder: 60.0}, white=gs.whiteToMove, replies={mate: 60.0})
    # The first visit evaluates the blunder and the second finds the mate.
    for simulations in (2, 100):
        counts, _ = visits(ChessAIAdapter(predictor, simulations=simulations), gs)
        assert counts[blunder] == 2
        assert sum(counts.values()) == simulations


@pytest.mark.parametrize("temperature", [0.0, 0.5])
def test_an_unvisited_move_is_played_when_every_visited_one_allows_mate(temperature):
    fen, blunder = BACK_RANK
    predictor = StubPredictor({blunder: 60.0, "h7h6": 1.0}, white=False, replies={"a1a8": 60.0})
    adapter = ChessAIAdapter(predictor, simulations=2)
    counts, _ = visits(adapter, GameState.from_fen(fen))
    assert counts[blunder] == 2
    assert adapter.select_move(GameState.from_fen(fen), temperature).uci == "h7h6"


# The king has two moves, and a rook mates on the back rank after either.
ALL_LOSE = ("2k5/6RR/8/8/8/8/8/3K4 b - - 0 1", "c8d8", "c8b8")


@pytest.mark.parametrize(
    "fen, first, second", [ALL_LOSE, flipped(*ALL_LOSE)], ids=["black", "white"]
)
def test_when_every_move_allows_mate_the_choice_is_by_visits(fen, first, second):
    gs = GameState.from_fen(fen)
    assert {move.getChessNotation() for move in gs.get_all_possible_moves()} == {first, second}
    predictor = StubPredictor({second: 1.0}, white=gs.whiteToMove)
    adapter = ChessAIAdapter(predictor, simulations=200)
    _, result = adapter.search(gs)
    counts, wdl = visits(adapter, gs)

    assert not result.lost.any()
    assert sum(counts.values()) == 200 and counts[second] > counts[first] > 0
    assert wdl[0] > 0.5  # Both mates were found.
    assert adapter.select_move(gs, 0.0).uci == second


def test_a_won_ending_is_preferred_over_a_draw():
    """The policy wants to stalemate (Qc1-c7); the search sees that it only draws."""
    gs = GameState.from_fen("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1")
    counts, _ = visits(ChessAIAdapter(MaterialPredictor({"c1c7": 2.0}), simulations=200), gs)
    assert 0 < counts["c1c7"] < max(counts.values())


@pytest.fixture
def about_to_repeat():
    """White is a queen up, and Qe2-d1 would repeat a position for the third time."""
    moves = "d1d2 h8g8 d2d1 g8h8 d1d3 h8g8 d3d1 g8f7 d1e2 f7g8"
    game = play(GameState.from_fen("7k/8/8/8/8/8/6PP/3Q3K w - - 0 1"), *moves.split())
    assert not game.draw
    return game


def test_repetition_from_the_game_history_is_a_draw(about_to_repeat):
    predictor = StubPredictor({"e2d1": 9.0}, wdl=(0.9, 0.05, 0.05))
    adapter = ChessAIAdapter(predictor, simulations=1)
    _, wdl = visits(adapter, about_to_repeat)
    assert wdl == pytest.approx([0.0, 1.0, 0.0])
    assert predictor.calls == 1  # The repeated position is scored without the network.

    _, wdl = visits(adapter, GameState.from_fen(about_to_repeat.to_fen()))
    assert wdl == pytest.approx([0.05, 0.05, 0.9])  # A FEN alone has no history.


def test_a_winning_side_avoids_repeating(about_to_repeat):
    predictor = MaterialPredictor({"e2d1": 3.0})
    counts, _ = visits(ChessAIAdapter(predictor, simulations=200), about_to_repeat)
    assert 0 < counts["e2d1"] < max(counts.values())


def test_a_stopped_search_ends_early():
    stop = threading.Event()

    class Stopping(StubPredictor):
        def predict(self, board_tensor):
            if self.calls == 10:
                stop.set()
            return super().predict(board_tensor)

    gs = GameState()
    before = snapshot(gs)
    predictor = Stopping()
    with pytest.raises(SearchCancelled):
        ChessAIAdapter(predictor, simulations=100_000).select_move(gs, stop=stop)
    assert predictor.calls == 11
    assert snapshot(gs) == before


# --- Adapter ---------------------------------------------------------------------------


def test_zero_simulations_play_as_before_search_existed():
    """The expected game was recorded before the search was added."""
    adapter = ChessAIAdapter(NoisyPredictor(), rng=np.random.default_rng(7), simulations=0)
    gs, played = GameState(), []
    for _ in range(24):
        decision = adapter.select_move(gs)
        gs.makeMove(decision.move)
        played.append(decision.uci)
    assert played == (
        "f2f3 b8c6 g2g3 c6e5 b2b4 d7d6 a2a4 e5d7 b1c3 b7b6 c3e4 a7a5 "
        "f3f4 g7g5 f1h3 a8a6 e4c3 g8f6 d2d4 d7c5 h3e6 c8d7 e1d2 d8a8"
    ).split()


def test_reported_outcome_is_the_average_of_the_search():
    predictor = NoisyPredictor()
    adapter = ChessAIAdapter(predictor, simulations=60)
    gs = GameState.from_fen(MIDDLEGAME)
    _, average = visits(adapter, gs)
    _, network = predictor.predict(encode_game_state(gs))
    assert np.abs(average - network).max() > 0.1  # Otherwise this could not tell them apart.
    assert adapter.select_move(gs).wdl_probs == pytest.approx(average)


def test_temperature_controls_variety():
    adapter = ChessAIAdapter(NoisyPredictor(), simulations=60)
    gs = GameState.from_fen(MIDDLEGAME)
    counts, _ = visits(adapter, gs)

    def choose(temperature, top_p):
        decisions = [
            adapter.select_move(gs, temperature, top_p, np.random.default_rng(seed))
            for seed in range(12)
        ]
        assert all(d.wdl_probs.sum() == pytest.approx(1.0) for d in decisions)
        return {decision.uci: decision.probability for decision in decisions}

    best = max(counts, key=counts.get)
    assert choose(0.0, 0.95) == {best: 1.0}
    varied = choose(0.5, 1.0)
    assert len(varied) > 1
    total = sum(count**2 for count in counts.values())
    for uci, probability in varied.items():
        assert probability == pytest.approx(counts[uci] ** 2 / total)


def test_equal_visits_rank_by_policy():
    """Two simulations visit two moves once each."""
    predictor = StubPredictor({"a2a3": 5.0, "h2h3": 5.1})
    adapter = ChessAIAdapter(predictor, temperature=0.0, simulations=2)
    counts, _ = visits(adapter, GameState())
    assert (counts["a2a3"], counts["h2h3"]) == (1, 1)
    assert adapter.select_move(GameState()).uci == "h2h3"


def test_mate_in_one_skips_the_search():
    predictor = StubPredictor({"a1a7": 9.0})
    adapter = ChessAIAdapter(predictor, simulations=100)
    decision = adapter.select_move(GameState.from_fen("6k1/5ppp/8/8/8/8/8/R3K3 w Q - 0 1"))
    assert decision.uci == "a1a8"
    assert predictor.calls == 1


def test_negative_simulations_are_rejected():
    with pytest.raises(ValueError, match="simulations"):
        ChessAIAdapter(StubPredictor(), simulations=-1)

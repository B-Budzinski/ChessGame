"""Spatial (73, 8, 8) = 4,672 move action codec and GameState legal-move mask builder.

Flattened action layout matches ``nn.Conv2d(C, 73, 1).reshape(batch, 4672)``:
``index = plane * 64 + from_row * 8 + from_col`` in canonical side-to-move coordinates
(where ``from_row == 7`` is the active player's home rank and ``from_col 0..7`` is ``a..h``).

Runtime module: strictly depends on ``numpy`` and ``src.*`` only (never ``chess``).
"""
from __future__ import annotations

import numpy as np

from src.constants import Square
from src.game_engine import GameState

NUM_ACTION_PLANES: int = 73
ACTION_GRID_SHAPE: tuple[int, int, int] = (NUM_ACTION_PLANES, 8, 8)
VOCAB_SIZE: int = NUM_ACTION_PLANES * 8 * 8  # 4,672

# Planes 0..55: 8 queen-like ray directions * 7 step distances (1..7)
QUEEN_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (-1, 0),   # N  (toward opponent back rank)
    (-1, 1),   # NE
    (0, 1),    # E  (includes kingside castling at dist=2)
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W  (includes queenside castling at dist=2)
    (-1, -1),  # NW
)

# Planes 56..63: 8 knight jumps
KNIGHT_OFFSETS: tuple[tuple[int, int], ...] = (
    (-2, -1),
    (-2, 1),
    (-1, 2),
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
)

# Planes 64..72: 3 pawn capture/push deltas dc in (-1, 0, +1) * 3 underpromotions ('n', 'b', 'r')
UNDERPROMOTION_PIECES: tuple[str, ...] = ("n", "b", "r")

_FILES = "abcdefgh"
_RANKS = "12345678"
_PROMOS = "qrbn"
_RANK_MIRROR_TABLE = str.maketrans("12345678", "87654321")


def _coord_to_canonical_square(row: int, col: int) -> str:
    return f"{_FILES[col]}{8 - row}"


def _build_lookup_tables() -> tuple[dict[str, int], tuple[str | None, ...]]:
    uci_to_index: dict[str, int] = {}
    index_to_uci: list[str | None] = [None] * VOCAB_SIZE

    for from_row in range(8):
        for from_col in range(8):
            from_sq = _coord_to_canonical_square(from_row, from_col)
            sq_offset = from_row * 8 + from_col

            # 1. Queen-like rays (planes 0..55)
            for dir_idx, (dr, dc) in enumerate(QUEEN_DIRECTIONS):
                for dist in range(1, 8):
                    to_row = from_row + dr * dist
                    to_col = from_col + dc * dist
                    if not (0 <= to_row < 8 and 0 <= to_col < 8):
                        break
                    plane = dir_idx * 7 + (dist - 1)
                    idx = plane * 64 + sq_offset
                    base_uci = f"{from_sq}{_coord_to_canonical_square(to_row, to_col)}"
                    assert base_uci not in uci_to_index
                    uci_to_index[base_uci] = idx
                    index_to_uci[idx] = base_uci

                    # Queen promotions share 1-step forward planes from row 1 -> row 0
                    if from_row == 1 and to_row == 0 and abs(dc) <= 1 and dist == 1:
                        queen_promo_uci = f"{base_uci}q"
                        assert queen_promo_uci not in uci_to_index
                        uci_to_index[queen_promo_uci] = idx

            # 2. Knight jumps (planes 56..63)
            for knight_idx, (dr, dc) in enumerate(KNIGHT_OFFSETS):
                to_row = from_row + dr
                to_col = from_col + dc
                if 0 <= to_row < 8 and 0 <= to_col < 8:
                    plane = 56 + knight_idx
                    idx = plane * 64 + sq_offset
                    uci = f"{from_sq}{_coord_to_canonical_square(to_row, to_col)}"
                    assert uci not in uci_to_index
                    uci_to_index[uci] = idx
                    index_to_uci[idx] = uci

            # 3. Underpromotions (planes 64..72, valid only from row 1 -> row 0)
            if from_row == 1:
                to_row = 0
                for dc in (-1, 0, 1):
                    to_col = from_col + dc
                    if 0 <= to_col < 8:
                        to_sq = _coord_to_canonical_square(to_row, to_col)
                        for promo_idx, promo_char in enumerate(UNDERPROMOTION_PIECES):
                            plane = 64 + (dc + 1) * 3 + promo_idx
                            idx = plane * 64 + sq_offset
                            uci = f"{from_sq}{to_sq}{promo_char}"
                            assert uci not in uci_to_index
                            uci_to_index[uci] = idx
                            index_to_uci[idx] = uci

    return uci_to_index, tuple(index_to_uci)


_CANONICAL_UCI_TO_INDEX, _INDEX_TO_CANONICAL_UCI = _build_lookup_tables()


def mirror_uci_ranks(uci: str) -> str:
    """Vertically mirror rank digits ('1'..'8' <-> '8'..'1') in a 4- or 5-char UCI move."""
    norm = uci.strip().lower()
    if len(norm) not in (4, 5):
        raise ValueError(f"Invalid UCI move length: {uci!r}")
    if (
        norm[0] not in _FILES
        or norm[1] not in _RANKS
        or norm[2] not in _FILES
        or norm[3] not in _RANKS
        or (len(norm) == 5 and norm[4] not in _PROMOS)
    ):
        raise ValueError(f"Invalid UCI move syntax: {uci!r}")
    return norm.translate(_RANK_MIRROR_TABLE)


def canonicalize_uci(uci: str, white_to_move: bool) -> str:
    """Convert an active-board UCI string into side-to-move canonical coordinates."""
    if white_to_move:
        norm = uci.strip().lower()
        if len(norm) not in (4, 5):
            raise ValueError(f"Invalid UCI move length: {uci!r}")
        return norm
    return mirror_uci_ranks(uci)


def encode_uci_move(uci: str, white_to_move: bool = True) -> int:
    """Encode a UCI move string into its canonical ``[0, 4672)`` spatial action index."""
    canonical = uci if white_to_move else uci.translate(_RANK_MIRROR_TABLE)
    idx = _CANONICAL_UCI_TO_INDEX.get(canonical)
    if idx is None:
        canonical_norm = canonicalize_uci(uci, white_to_move=white_to_move)
        idx = _CANONICAL_UCI_TO_INDEX.get(canonical_norm)
        if idx is None:
            raise ValueError(
                f"Move {uci!r} (canonical {canonical_norm!r}) is not a valid chess displacement"
            )
    return idx


def decode_canonical_uci(index: int, is_pawn_on_source: bool = False) -> str:
    """Decode an action index to canonical UCI, disambiguating 8th-rank queen promotions."""
    if not (0 <= index < VOCAB_SIZE):
        raise ValueError(f"Action index out of range [0, {VOCAB_SIZE}): {index}")

    canonical_uci = _INDEX_TO_CANONICAL_UCI[index]
    if canonical_uci is None:
        raise ValueError(f"Action index {index} corresponds to an off-board displacement")

    if (
        is_pawn_on_source
        and len(canonical_uci) == 4
        and canonical_uci[1] == "7"
        and canonical_uci[3] == "8"
        and abs(ord(canonical_uci[2]) - ord(canonical_uci[0])) <= 1
    ):
        return f"{canonical_uci}q"
    return canonical_uci


def decode_move_index(index: int, gs: GameState) -> str:
    """Decode a ``[0, 4672)`` action index back to the position's active UCI move string."""
    if not (0 <= index < VOCAB_SIZE):
        raise ValueError(f"Action index out of range [0, {VOCAB_SIZE}): {index}")

    from_col = index % 8
    canon_from_row = (index // 8) % 8
    actual_from_row = canon_from_row if gs.whiteToMove else 7 - canon_from_row
    active_pawn = Square.wp if gs.whiteToMove else Square.bp
    is_pawn = gs.board[actual_from_row][from_col] == active_pawn

    canonical_uci = decode_canonical_uci(index, is_pawn_on_source=is_pawn)
    return canonical_uci if gs.whiteToMove else canonical_uci.translate(_RANK_MIRROR_TABLE)


def build_legal_move_mask(gs: GameState) -> np.ndarray:
    """Construct a ``(4672,)`` boolean mask with ``True`` at all legal action indices."""
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    white_to_move = gs.whiteToMove
    for move in gs.get_all_possible_moves():
        idx = encode_uci_move(move.getChessNotation(), white_to_move=white_to_move)
        mask[idx] = True
    return mask

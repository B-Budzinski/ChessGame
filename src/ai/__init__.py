"""Runtime AI encoding, move action codec, and model-agnostic inference adapter.

NOTE: Offline training/evaluation helpers that depend on ``python-chess`` live in
``src.ai.offline_chess`` and MUST NOT be imported here so normal Pygame gameplay
remains free of ``chess`` and training-only dependencies.
"""
from src.ai.adapter import (
    AIMoveDecision,
    ChessAIAdapter,
    PolicyValuePredictor,
    compute_masked_policy_probs,
    normalize_wdl_output,
)
from src.ai.board_encoder import (
    BOARD_TENSOR_SHAPE,
    ENCODING_VERSION,
    MAX_HALFMOVE_CLOCK,
    NUM_BOARD_PLANES,
    PACKED_BOARD_BYTES,
    canonical_row,
    encode_game_state,
    pack_board_tensors,
    unpack_board_tensors,
)
from src.ai.move_codec import (
    ACTION_GRID_SHAPE,
    NUM_ACTION_PLANES,
    VOCAB_SIZE,
    build_legal_move_mask,
    canonicalize_uci,
    decode_canonical_uci,
    decode_move_index,
    encode_uci_move,
    mirror_uci_ranks,
)

__all__ = [
    "ACTION_GRID_SHAPE",
    "AIMoveDecision",
    "BOARD_TENSOR_SHAPE",
    "ChessAIAdapter",
    "ENCODING_VERSION",
    "MAX_HALFMOVE_CLOCK",
    "NUM_ACTION_PLANES",
    "NUM_BOARD_PLANES",
    "PACKED_BOARD_BYTES",
    "PolicyValuePredictor",
    "VOCAB_SIZE",
    "build_legal_move_mask",
    "canonical_row",
    "canonicalize_uci",
    "compute_masked_policy_probs",
    "decode_canonical_uci",
    "decode_move_index",
    "encode_game_state",
    "encode_uci_move",
    "mirror_uci_ranks",
    "normalize_wdl_output",
    "pack_board_tensors",
    "unpack_board_tensors",
]

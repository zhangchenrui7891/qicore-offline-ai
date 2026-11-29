"""Bounded decoder-only reference model for the training workflow."""

from .decoder import (
    HARD_MAX_PARAMS,
    HARD_MAX_SEQ_LEN,
    DecoderOnlyTransformer,
    ModelConfig,
)

__all__ = [
    "HARD_MAX_PARAMS",
    "HARD_MAX_SEQ_LEN",
    "DecoderOnlyTransformer",
    "ModelConfig",
]

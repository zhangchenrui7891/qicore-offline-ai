"""Streaming data for the byte-level reference model."""

from .streaming import StreamingTextData, collate_next_byte

__all__ = ["StreamingTextData", "collate_next_byte"]

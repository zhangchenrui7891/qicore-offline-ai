"""Pack a continuous byte stream into causal language-model batches."""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import BinaryIO

import torch
from torch import Tensor

from qicore_training.backends.base import DataBackend


def collate_next_byte(
    window: list[int], batch_size: int, seq_len: int
) -> tuple[Tensor, Tensor]:
    """Split B*T+1 consecutive byte IDs into B rows with next-byte labels."""
    if len(window) != batch_size * seq_len + 1:
        raise ValueError("expected exactly batch_size * seq_len + 1 bytes")
    ids = torch.tensor(window, dtype=torch.long)
    return ids[:-1].view(batch_size, seq_len), ids[1:].view(batch_size, seq_len)


def _repeat_bytes(stream: BinaryIO) -> Iterator[int]:
    while True:
        block = stream.read(8192)
        if not block:
            raise ValueError("the training corpus is empty")
        while block:
            yield from block
            block = stream.read(8192)
        stream.seek(0)


class StreamingTextData(DataBackend):
    """Map raw UTF-8 bytes to IDs 0..255, looping at EOF without padding."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(__file__).with_name("tiny.txt") if path is None else Path(path)

    def batches(self, batch_size: int, seq_len: int) -> Iterator[tuple[Tensor, Tensor]]:
        """Start a fresh deterministic stream on each call; keep one batch in memory."""
        if batch_size < 1 or not 1 <= seq_len <= 2048:
            raise ValueError(
                "batch_size must be positive and seq_len must be in 1..2048"
            )
        with self.path.open("rb") as stream:
            byte_ids = _repeat_bytes(stream)
            first = next(byte_ids)
            while True:
                window = [first, *islice(byte_ids, batch_size * seq_len)]
                first = window[-1]
                yield collate_next_byte(window, batch_size, seq_len)

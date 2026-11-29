"""Stream instruction/response pairs with answer-only next-byte targets."""

import json
from collections.abc import Iterator
from pathlib import Path

import torch

from qicore_training.backends.base import Batch, DataBackend


def encode_prompt(instruction: str) -> bytes:
    return f"User: {instruction}\nAssistant:\n".encode()


class InstructionData(DataBackend):
    def __init__(self, path: Path):
        self.path = path

    def batches(self, batch_size: int, seq_len: int) -> Iterator[Batch]:
        if batch_size < 1 or not 1 <= seq_len <= 2048:
            raise ValueError("Invalid batch dimensions")
        inputs = []
        labels = []
        with self.path.open(encoding="utf-8") as stream:
            while True:
                for line in stream:
                    record = json.loads(line)
                    prefix = encode_prompt(record["instruction"])
                    answer = record["response"].encode()
                    if not answer or b"\0" in answer:
                        raise ValueError("Responses must contain text without NUL")
                    # Reserve the NUL byte as end of response for this text corpus.
                    sequence = prefix + answer + b"\0"
                    size = len(sequence) - 1
                    if size > seq_len:
                        raise ValueError(f"Example {record['id']} exceeds context")
                    padding = seq_len - size
                    inputs.append(list(sequence[:-1]) + [0] * padding)
                    labels.append(
                        [-100] * (len(prefix) - 1)
                        + list(answer)
                        + [0]
                        + [-100] * padding
                    )
                    if len(inputs) == batch_size:
                        yield torch.tensor(inputs), torch.tensor(labels)
                        inputs.clear()
                        labels.clear()
                if stream.tell() == 0:
                    raise ValueError("Empty instruction corpus")
                stream.seek(0)

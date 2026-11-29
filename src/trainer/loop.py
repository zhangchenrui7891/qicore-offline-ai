"""Backend-independent next-token training loop."""

from collections.abc import Iterator
from dataclasses import dataclass

from qicore_training.backends.base import DataBackend, TrainingBackend


@dataclass
class Trainer:
    backend: TrainingBackend
    data: DataBackend

    def train(
        self, steps: int, batch_size: int, seq_len: int, start_step: int = 0
    ) -> Iterator[tuple[int, float]]:
        if min(steps, batch_size, seq_len) < 1:
            raise ValueError("steps, batch_size and seq_len must be positive")
        batches = self.data.batches(batch_size, seq_len)
        for _ in range(start_step):
            next(batches)
        for step in range(start_step + 1, start_step + steps + 1):
            try:
                batch = next(batches)
            except StopIteration as exc:
                raise ValueError(f"Data stream exhausted before step {step}") from exc
            yield step, self.backend.train_step(batch)

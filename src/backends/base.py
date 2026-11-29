"""Contracts shared by the training loop, data sources and execution backends."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

Batch = tuple[Tensor, Tensor]


class DataBackend(ABC):
    @abstractmethod
    def batches(self, batch_size: int, seq_len: int) -> Iterator[Batch]:
        """Yield integer input IDs and next-token targets, both shaped [B, T]."""


class CheckpointManager(ABC):
    @abstractmethod
    def save_checkpoint(self, path: Path, step: int) -> None:
        """Persist training state and the number of completed steps."""

    @abstractmethod
    def load_checkpoint(self, path: Path) -> int:
        """Restore training state and return the number of completed steps."""


class TrainingBackend(CheckpointManager):
    @abstractmethod
    def train_step(self, batch: Batch) -> float:
        """Apply one optimizer update and return its mean per-token loss."""

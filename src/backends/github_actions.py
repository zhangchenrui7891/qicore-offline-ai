"""Single-device or two-process CPU/Gloo backend for GitHub validation."""

import math
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from qicore_training.model import HARD_MAX_PARAMS, HARD_MAX_SEQ_LEN, ModelConfig

from .base import Batch, TrainingBackend


class GitHubActionsBackend(TrainingBackend):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 3e-4,
        device: str | torch.device = "cpu",
        *,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("The validation backend supports CPU or one CUDA device.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if sum(p.numel() for p in model.parameters()) > HARD_MAX_PARAMS:
            raise ValueError("The model exceeds the validation parameter limit.")
        self.process_group = process_group
        self.world_size = dist.get_world_size(process_group) if process_group else 1
        if process_group is not None and (
            self.device.type != "cpu"
            or dist.get_backend(process_group) != "gloo"
            or self.world_size > 2
        ):
            raise ValueError(
                "Distributed validation supports at most two Gloo CPU ranks."
            )
        self.model = model.to(self.device)
        self.training_model = (
            DistributedDataParallel(self.model, process_group=process_group)
            if self.world_size > 1
            else self.model
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, foreach=False
        )

    def train_step(self, batch: Batch) -> float:
        inputs, targets = batch
        if inputs.ndim != 2 or inputs.shape != targets.shape or not inputs.numel():
            raise ValueError("Expected matching, nonempty [batch, sequence] tensors.")
        if inputs.dtype != torch.long or targets.dtype != torch.long:
            raise ValueError("Expected torch.long token IDs and targets.")
        if inputs.shape[1] > HARD_MAX_SEQ_LEN:
            raise ValueError("The batch exceeds the validation sequence limit.")
        self.training_model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.training_model(inputs.to(self.device))
        labels = targets.to(self.device).flatten()
        loss_sum = F.cross_entropy(logits.flatten(0, 1), labels, reduction="sum")
        totals = torch.stack(
            (loss_sum.detach().double(), labels.ne(-100).sum().double())
        )
        if self.world_size > 1:
            dist.all_reduce(totals, group=self.process_group)
        global_sum, global_count = totals.tolist()
        if global_count == 0:
            raise ValueError("The global batch has no labeled tokens.")
        value = global_sum / global_count
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite training loss.")
        # DDP averages gradients across ranks. Account for differing counts of
        # labeled tokens so the update matches the global token-mean objective.
        (loss_sum * (self.world_size / global_count)).backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return value

    def save_checkpoint(self, path: Path, step: int) -> None:
        if self.world_size > 1 and dist.get_rank(self.process_group) != 0:
            return
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": 1,
            "step": step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        config = getattr(self.model, "config", None)
        if isinstance(config, ModelConfig):
            state["model_config"] = asdict(config)
        # Use the same filesystem so readers only see complete checkpoints.
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            with temp_path.open("wb") as output:
                torch.save(state, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    def load_checkpoint(self, path: Path) -> int:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != 1:
            raise ValueError("Unsupported checkpoint version.")
        step = state["step"]
        if type(step) is not int or step < 0:
            raise ValueError("Invalid checkpoint step.")
        config = getattr(self.model, "config", None)
        if (
            isinstance(config, ModelConfig)
            and "model_config" in state
            and state["model_config"] != asdict(config)
        ):
            raise ValueError(
                "Checkpoint model configuration differs from the requested model."
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        return step

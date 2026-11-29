"""Run the bounded Track A reference workload."""

import argparse
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from qicore_training.backends import GitHubActionsBackend
from qicore_training.backends.base import Batch, DataBackend
from qicore_training.data import StreamingTextData
from qicore_training.data.instruction import InstructionData
from qicore_training.model import DecoderOnlyTransformer, ModelConfig
from qicore_training.trainer import Trainer


@dataclass
class RankData(DataBackend):
    """Slice a deterministic global batch into equal, disjoint row ranges."""

    source: DataBackend
    rank: int
    world_size: int

    def batches(self, batch_size: int, seq_len: int) -> Iterator[Batch]:
        if batch_size % self.world_size:
            raise ValueError("Global batch size must be divisible by the world size.")
        size = batch_size // self.world_size
        rows = slice(self.rank * size, (self.rank + 1) * size)
        for inputs, targets in self.source.batches(batch_size, seq_len):
            yield inputs[rows], targets[rows]


@contextmanager
def runtime(device: str):
    launched = "RANK" in os.environ
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 2) or (
        world_size == 2 and (not launched or device != "cpu")
    ):
        raise ValueError("Use one device or launch two CPU processes with torchrun.")
    initialize_gloo = launched and device == "cpu"
    if initialize_gloo:
        dist.init_process_group("gloo")
    try:
        yield dist.group.WORLD if initialize_gloo else None
    finally:
        if initialize_gloo:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=("tiny", "100m"), default="tiny")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--instructions",
        type=Path,
        help="Stream instruction JSONL with answer-only loss",
    )
    parser.add_argument(
        "--resume", type=Path, help="Continue a matching training checkpoint"
    )
    args = parser.parse_args()
    output_dir = args.output_dir or Path("runs") / args.model
    with runtime(args.device) as group:
        rank = dist.get_rank(group) if group is not None else 0
        world_size = dist.get_world_size(group) if group is not None else 1
        torch.set_num_threads(min(2, torch.get_num_threads()))
        torch.manual_seed(42)
        seq_len = 512 if args.instructions else 128
        config = (
            ModelConfig.exact_100m(seq_len)
            if args.model == "100m"
            else ModelConfig(max_seq_len=seq_len)
        )
        model = DecoderOnlyTransformer(config)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if count != config.parameter_count or (
            args.model == "100m" and count != 100_000_000
        ):
            raise RuntimeError(f"Unexpected trainable parameter count: {count}")
        backend = GitHubActionsBackend(model, device=args.device, process_group=group)
        data = (
            InstructionData(args.instructions)
            if args.instructions
            else StreamingTextData()
        )
        start = backend.load_checkpoint(args.resume) if args.resume else 0
        trainer = Trainer(backend, RankData(data, rank, world_size))
        losses = []
        started = time.perf_counter()
        for step, loss in trainer.train(
            steps=10, batch_size=2, seq_len=seq_len, start_step=start
        ):
            losses.append(loss)
            if rank == 0:
                print(f"step={step:02d} loss={loss:.6f}", flush=True)
        elapsed = time.perf_counter() - started
        if rank != 0:
            return
        low, high = min(losses), max(losses)
        levels = "▁▂▃▄▅▆▇█"
        curve = "".join(
            levels[round(7 * (loss - low) / (high - low))] if high > low else levels[0]
            for loss in losses
        )
        print(f"loss {curve}  min={low:.4f} max={high:.4f}")
        output_dir.mkdir(parents=True, exist_ok=True)
        backend.save_checkpoint(output_dir / "checkpoint.pt", step)
        metrics = {
            "parameter_count": count,
            "model_config": asdict(config),
            "batch_size": 2,
            "per_rank_batch_size": 2 // world_size,
            "world_size": world_size,
            "seq_len": seq_len,
            "steps": step,
            "seed": 42,
            "device": args.device,
            "loss": losses,
            "final_loss": losses[-1],
            "training_seconds": elapsed,
        }
        temporary_metrics = output_dir / "metrics.json.tmp"
        temporary_metrics.write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary_metrics.replace(output_dir / "metrics.json")


if __name__ == "__main__":
    main()

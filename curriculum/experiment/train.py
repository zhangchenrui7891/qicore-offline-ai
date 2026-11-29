"""Bounded CPU readout fine-tuning of an existing 100M decoder."""

import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from qicore_training.data.instruction import encode_prompt
from qicore_training.model.decoder import DecoderOnlyTransformer, ModelConfig

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def collect(model, records):
    """Cache the exact frozen prefix and select only supervised token positions."""
    xs, residuals, targets = [], [], []
    last = model.blocks[-1]
    for record in records:
        prefix = encode_prompt(record["instruction"])
        answer = record["response"].encode() + b"\0"
        sequence = prefix + answer
        ids = torch.tensor(list(sequence[:-1])).unsqueeze(0)
        length = ids.shape[1]
        if length > model.config.max_seq_len or b"\0" in answer[:-1]:
            raise ValueError(f"Invalid record: {record['id']}")
        cos, sin = model.rope_cos[:length], model.rope_sin[:length]
        residual = model.embedding(ids)
        for block in model.blocks[:-1]:
            residual = block(residual, cos, sin)
        residual = residual + last.attention(last.attention_norm(residual), cos, sin)
        residual = residual[0, len(prefix) - 1 :]
        normalized = last.ffn_norm(residual)
        hidden = F.silu(last.gate(normalized)) * last.up(normalized)
        if not xs:
            logits = readout(model, hidden, residual)
            expected = model(ids)[0, len(prefix) - 1 :]
            torch.testing.assert_close(logits, expected, atol=2e-4, rtol=1e-4)
        xs.append(hidden)
        residuals.append(residual)
        targets.append(torch.tensor(list(answer)))
    return torch.cat(xs), torch.cat(residuals), torch.cat(targets)


def readout(model, hidden, residual):
    final = model.norm(residual + model.blocks[-1].down(hidden))
    return F.linear(final, model.embedding.weight)


@torch.no_grad()
def nll(model, hidden, residual, targets):
    total = 0.0
    for start in range(0, len(targets), 256):
        section = slice(start, start + 256)
        logits = readout(model, hidden[section], residual[section])
        total += F.cross_entropy(logits, targets[section], reduction="sum").item()
    return total / len(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "runs/engineering-cycle/latest.pt"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/engineering-experiment"
    )
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(3)
    torch.manual_seed(812)
    # Pin the input before reading it; the cycle worker atomically rotates latest.pt.
    args.output.mkdir(parents=True, exist_ok=False)
    pinned = args.output / "source.pt"
    try:
        pinned.hardlink_to(args.source)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(args.source, pinned)
    source_hash = digest(pinned)
    source = torch.load(pinned, map_location="cpu", weights_only=True, mmap=True)
    cfg = ModelConfig(**source["model_config"])
    if cfg.parameter_count != 100_000_000:
        raise ValueError("Expected exact-100M source")
    model = DecoderOnlyTransformer(cfg)
    model.load_state_dict(source["model"])
    model.requires_grad_(False)
    model.blocks[-1].down.requires_grad_(True)
    model.norm.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.0003, weight_decay=0.01)
    paths = [
        ROOT / "curriculum/train.jsonl",
        ROOT / "curriculum/experiment/original.jsonl",
    ]
    records = [
        json.loads(line) for path in paths for line in path.read_text().splitlines()
    ]
    if len({r["instruction"] for r in records}) != len(records):
        raise ValueError("Duplicate training prompt")
    wall = time.monotonic()
    cpu = time.process_time()
    hidden, residual, targets = collect(model, records)
    before = nll(model, hidden, residual, targets)
    batches = iter(())
    steps = 0
    seen = 0
    while (
        steps < args.steps
        and time.process_time() - cpu < 285
        and time.monotonic() - wall < 285
    ):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(torch.randperm(len(targets)).split(128))
            batch = next(batches)
        logits = readout(model, hidden[batch], residual[batch])
        loss = F.cross_entropy(logits, targets[batch])
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        seen += len(batch)
        steps += 1
    after = nll(model, hidden, residual, targets)
    if not steps or not math.isfinite(after):
        raise RuntimeError("Training did not complete")
    metrics = {
        "source_sha256": source_hash,
        "source_step": source["step"],
        "seed": 812,
        "parameter_count": cfg.parameter_count,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "additional_steps": steps,
        "cpu_seconds": time.process_time() - cpu,
        "elapsed_seconds": time.monotonic() - wall,
        "torch_version": torch.__version__,
        "corpus_sha256": {p.name: digest(p) for p in paths},
        "training_records": len(records),
        "supervised_tokens": len(targets),
        "tokens_visited": seen,
        "train_answer_byte_nll_before": before,
        "train_answer_byte_nll_after": after,
    }
    checkpoint = {
        "model_config": asdict(cfg),
        "model": model.state_dict(),
        "step": source["step"] + steps,
    }
    temp = args.output / "checkpoint.tmp"
    torch.save(checkpoint, temp)
    os.replace(temp, args.output / "checkpoint.pt")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()

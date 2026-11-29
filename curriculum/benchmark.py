"""Greedy, bounded engineering-instruction checks. Run from the repository root."""

import argparse
import ast
import json
import shlex
from hashlib import sha256
from pathlib import Path

import torch

from qicore_training.data.instruction import encode_prompt
from qicore_training.model import DecoderOnlyTransformer, ModelConfig

SUITE = Path(__file__).with_name("benchmark_v1.jsonl")
OUTPUT_LIMIT = 64


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def normalized(text: str, check: str):
    line = text.removesuffix("\n").strip(" \t")
    if not line or "\n" in line or "\r" in line:
        raise ValueError("expected one nonempty line")
    if check == "argv":
        return shlex.split(line, posix=True)
    if check == "json":
        value = json.loads(line, object_pairs_hook=unique_fields)
        return json.dumps(value, sort_keys=True, allow_nan=False)
    if check in {"expr", "stmt"}:
        if "#" in line:
            raise ValueError("only Python syntax requested")
        tree = ast.parse(line, mode="eval" if check == "expr" else "exec")
        return ast.dump(tree)
    if check == "literal":
        return line
    raise ValueError(f"unknown checker {check}")


def judge(case: dict, answer: bytes, ended: bool) -> str:
    check = case["check"]
    accepted = [normalized(ref, check) for ref in case["accepted"]]
    if not ended:
        return "missing_eos"
    try:
        candidate = normalized(answer.decode("utf-8"), check)
    except (ValueError, SyntaxError):
        return "invalid_format"
    return "pass" if candidate in accepted else "wrong_answer"


@torch.inference_mode()
def generate(model, instruction: str) -> tuple[bytes, bool]:
    prompt = list(encode_prompt(instruction))
    if len(prompt) + OUTPUT_LIMIT > model.config.max_seq_len:
        raise ValueError("benchmark needs room for the prompt and 64 response bytes")
    ids = prompt.copy()
    for _ in range(OUTPUT_LIMIT + 1):
        token = model(torch.tensor([ids]))[0, -1].argmax().item()
        if token == 0:
            return bytes(ids[len(prompt) :]), True
        if len(ids) == len(prompt) + OUTPUT_LIMIT:
            break
        ids.append(token)
    return bytes(ids[len(prompt) :]), False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    config = ModelConfig(**state["model_config"])
    model = DecoderOnlyTransformer(config)
    model.load_state_dict(state["model"])
    model.eval()
    suite = SUITE.read_bytes()
    results = []
    for line in suite.splitlines():
        case = json.loads(line)
        answer, ended = generate(model, case["instruction"])
        results.append(
            {
                "id": case["id"],
                "verdict": judge(case, answer, ended),
                "generated_hex": answer.hex(),
                "ended": ended,
            }
        )
    print(
        json.dumps(
            {
                "suite": SUITE.name,
                "suite_sha256": sha256(suite).hexdigest(),
                "parameters": config.parameter_count,
                "step": state["step"],
                "response_byte_limit": OUTPUT_LIMIT,
                "passed": sum(row["verdict"] == "pass" for row in results),
                "total": len(results),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

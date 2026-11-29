"""Check exact output on the two held-out, format-constrained questions."""

import argparse
import json
from pathlib import Path

import torch

from qicore_training.data.instruction import encode_prompt
from qicore_training.model import DecoderOnlyTransformer, ModelConfig


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    config = ModelConfig(**state.get("model_config", {"max_seq_len": 512}))
    model = DecoderOnlyTransformer(config)
    model.load_state_dict(state["model"])
    step = state["step"]
    model.eval()
    results = []
    with Path(__file__).with_name("heldout.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            prompt = list(encode_prompt(row["instruction"]))
            if len(prompt) >= model.config.max_seq_len:
                raise ValueError(f"Prompt exceeds evaluation context: {row['id']}")
            answer = bytearray()
            for _ in range(min(64, model.config.max_seq_len - len(prompt))):
                token = (
                    model(torch.tensor([prompt + list(answer)]))[0, -1].argmax().item()
                )
                if token == 0:
                    break
                answer.append(token)
            results.append(
                {
                    "id": row["id"],
                    "exact": answer == row["response"].encode() and token == 0,
                    "generated_hex": answer.hex(),
                }
            )
    print(
        json.dumps(
            {
                "step": step,
                "passed": sum(r["exact"] for r in results),
                "total": len(results),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

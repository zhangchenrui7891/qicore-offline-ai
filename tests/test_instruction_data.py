import json

from qicore_training.data.instruction import InstructionData, encode_prompt


def test_only_response_and_terminator_are_targets(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"id": "one", "instruction": "写", "response": "好"}))
    inputs, labels = next(InstructionData(path).batches(2, 64))
    prefix = encode_prompt("写")
    for tokens, target in zip(inputs.tolist(), labels.tolist(), strict=True):
        assert bytes(tokens[: len(prefix)]) == prefix
        assert target[: len(prefix) - 1] == [-100] * (len(prefix) - 1)
        assert [x for x in target if x != -100] == [*"好".encode(), 0]
        assert target[len(prefix) + len("好".encode()) :] == [-100] * (
            64 - len(prefix) - 3
        )

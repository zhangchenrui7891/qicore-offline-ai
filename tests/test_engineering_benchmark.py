import json
from pathlib import Path
from runpy import run_path

import pytest

CURRICULUM = Path(__file__).resolve().parents[1] / "curriculum"
judge = run_path(str(CURRICULUM / "benchmark.py"))["judge"]
CASES = {
    case["id"]: case
    for case in map(
        json.loads, (CURRICULUM / "benchmark_v1.jsonl").read_bytes().splitlines()
    )
}


def test_all_benchmark_references_are_achievable_and_not_training_prompts():
    training = {
        json.loads(line)["instruction"]
        for line in (CURRICULUM / "train.jsonl").read_bytes().splitlines()
    }
    assert len(CASES) == 6
    for case in CASES.values():
        assert case["instruction"] not in training
        for reference in case["accepted"]:
            answer = reference.encode()
            assert len(answer) <= 64
            assert judge(case, answer, True) == "pass"


@pytest.mark.parametrize(
    ("name", "answer", "verdict"),
    [
        ("git-branch", "git branch   --show-current", "pass"),
        ("git-file", "git diff -- ./src/cache.py", "pass"),
        ("git-file", "git diff -- src/cache.py && git status", "wrong_answer"),
        ("incident-json", '{"retry":false,"failed":"lint"}', "pass"),
        ("incident-json", '{"retry":0,"failed":"lint"}', "wrong_answer"),
        (
            "incident-json",
            '{"retry":true,"retry":false,"failed":"lint"}',
            "invalid_format",
        ),
        ("http-range", "(400 <= s < 500)", "pass"),
        ("http-range", "400 <= s <= 500", "wrong_answer"),
        ("test-boundary", "assert ready(5) is True # extra", "invalid_format"),
        ("test-boundary", "assert ready(5); print('x')", "wrong_answer"),
        ("clarify-retry", "B，因为", "wrong_answer"),
    ],
)
def test_checks(name, answer, verdict):
    assert judge(CASES[name], answer.encode(), True) == verdict


def test_unterminated_output_and_invalid_utf8_fail():
    assert judge(CASES["clarify-retry"], b"B", False) == "missing_eos"
    assert judge(CASES["clarify-retry"], b"\xff", True) == "invalid_format"

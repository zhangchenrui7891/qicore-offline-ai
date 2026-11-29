import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

spec = importlib.util.spec_from_file_location(
    "chat_zh", Path(__file__).resolve().parents[1] / "scripts/chat_zh.py"
)
assert spec and spec.loader
chat_zh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat_zh)


def response(*parts):
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) for p in parts
    ]
    return ("\n\n".join([*lines, "data: [DONE]"]) + "\n").encode()


def test_streaming_and_followup(monkeypatch):
    chat = chat_zh.Chat(8765, 64)
    requests = []
    chunks = []
    responses = iter((response("你好", "！"), response("记得，你叫小林。")))

    def open_response(request, timeout):
        assert timeout == 180
        requests.append(json.loads(request.data))
        return io.BytesIO(next(responses))

    monkeypatch.setattr(chat.client, "open", open_response)
    assert chat.reply("我叫小林。", chunks.append) == "你好！"
    assert chunks == ["你好", "！"]
    chat.reply("我叫什么？", chunks.append)
    assert [m["content"] for m in requests[-1]["messages"][1:]] == [
        "我叫小林。",
        "你好！",
        "我叫什么？",
    ]


def test_stream_rejects_incomplete_response():
    with pytest.raises(ValueError, match="中途断开"):
        chat_zh.stream_reply([b'data: {"choices": []}\n'], lambda part: None)


def test_context_overflow_drops_oldest_pair(monkeypatch):
    chat = chat_zh.Chat(8765, 64)
    chat.history = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": "近期问题"},
        {"role": "assistant", "content": "近期回答"},
    ]
    requests = []

    def open_response(request, timeout):
        requests.append(json.loads(request.data)["messages"])
        if len(requests) == 1:
            body = io.BytesIO(b'{"error":{"type":"exceed_context_size_error"}}')
            raise HTTPError(chat.url, 400, "Context overflow", {}, body)
        return io.BytesIO(response("新回答"))

    monkeypatch.setattr(chat.client, "open", open_response)
    assert chat.reply("新问题", lambda part: None) == "新回答"
    assert requests[1][1:] == requests[0][3:]
    assert [message["content"] for message in chat.history] == [
        "近期问题",
        "近期回答",
        "新问题",
        "新回答",
    ]

"""Stream a Chinese conversation from a local llama-server."""

import argparse
import json
from collections.abc import Callable, Iterable
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

SYSTEM = "你是栖核中文助手。请用自然、简明的简体中文回答。用户明确要求其他语言时，按其要求回答。"
HISTORY_LIMIT = 8


def stream_reply(lines: Iterable[bytes], emit: Callable[[str], None]) -> str:
    parts = []
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line.removeprefix(b"data:").strip()
        if data == b"[DONE]":
            return "".join(parts)
        event = json.loads(data)
        if "error" in event:
            raise ValueError(str(event["error"]))
        for choice in event.get("choices", []):
            part = choice.get("delta", {}).get("content")
            if part:
                emit(part)
                parts.append(part)
    raise ValueError("模型回复中途断开。")


class Chat:
    def __init__(self, port: int, max_tokens: int):
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.client = build_opener(ProxyHandler({}))
        self.max_tokens = max_tokens
        self.history: list[dict[str, str]] = []

    def reply(self, prompt: str, emit: Callable[[str], None]) -> str:
        message = {"role": "user", "content": prompt}
        messages = [
            {"role": "system", "content": SYSTEM},
            *self.history,
            message,
        ]
        payload = {
            "model": "qicore-zh",
            "messages": messages,
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": 0.6,
            "top_p": 0.9,
        }
        while True:
            request = Request(
                self.url,
                data=json.dumps(payload, ensure_ascii=False).encode(),
                headers={"Content-Type": "application/json"},
            )
            try:
                response = self.client.open(request, timeout=180)
            except HTTPError as exc:
                with exc:
                    raw = exc.read(8192)
                # llama-server reports context overflow before streaming any tokens.
                if exc.code in (400, 413) and b"exceed_context_size_error" in raw:
                    if len(messages) > 2:
                        del messages[1:3]
                        continue
                    raise ValueError(
                        "这条消息超出了上下文长度，请缩短后重试。"
                    ) from exc
                raise ValueError(f"模型服务返回 HTTP {exc.code}。") from exc
            with response:
                answer = stream_reply(response, emit)
            break
        if not answer.strip():
            raise ValueError("模型没有返回可显示的内容。")
        self.history = [
            *messages[1:],
            {"role": "assistant", "content": answer},
        ][-2 * HISTORY_LIMIT :]
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompt", help="回答一条消息后退出")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.max_tokens <= 2048:
        parser.error("端口须在 1–65535，生成上限须在 1–2048")
    chat = Chat(args.port, args.max_tokens)

    def answer(prompt):
        chat.reply(prompt, lambda part: print(part, end="", flush=True))
        print()

    if args.prompt is not None:
        try:
            answer(args.prompt)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"对话失败：{exc}\n")
        return

    print("栖核中文对话。/clear 清空会话，/quit 退出。")
    while True:
        try:
            prompt = input("\n你：").strip()
            if prompt == "/quit":
                return
            if prompt == "/clear":
                chat.history.clear()
                print("会话已清空。")
            elif prompt:
                print("栖核：", end="", flush=True)
                answer(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            return
        except (OSError, ValueError) as exc:
            print(f"\n对话失败：{exc}")


if __name__ == "__main__":
    main()

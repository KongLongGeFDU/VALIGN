"""Module-level chat helper with token accounting, used by judge/judge_stance.py."""

from __future__ import annotations

import threading
import time
from typing import Any

from api_calling import init_client

_clients: dict[tuple[str, str | None], Any] = {}
_usage = {"prompt_tokens": 0, "completion_tokens": 0}
_lock = threading.Lock()


def chat(
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int = 2048,
    temperature: float = 0,
    reasoning_effort: str | None = None,
    max_retries: int = 8,
) -> str:
    key = (model, reasoning_effort)
    with _lock:
        if key not in _clients:
            _clients[key] = init_client(model, thinking_level=reasoning_effort)
        client = _clients[key]
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat(messages, max_tokens=max_tokens, temperature=temperature)
            usage = resp.get("usage") or {}
            with _lock:
                _usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                _usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            return resp["choices"][0]["message"]["content"] or ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < max_retries:
                time.sleep(min(2 * 2 ** attempt, 60))
    raise RuntimeError(f"chat failed after {max_retries + 1} attempts: {last}")


def get_token_usage() -> dict[str, int]:
    with _lock:
        return dict(_usage)


def reset_token_usage() -> None:
    with _lock:
        _usage.update(prompt_tokens=0, completion_tokens=0)

"""OpenAI-compatible chat client for the judge and paraphrase scripts.

Configure the endpoint the same way as codes/paper/run_multi_llm_audit.py:

    export VALIGN_LLM_BASE_URL=...   # any OpenAI-compatible endpoint
    export VALIGN_LLM_API_KEY=...

Responses are returned as plain dicts (``choices``, ``usage``), the shape the
calling scripts index into.
"""

from __future__ import annotations

import os
from typing import Any

from openai import OpenAI


class ChatClient:
    def __init__(self, model: str, thinking_level: str | None = None, timeout: float = 3600) -> None:
        base_url = os.environ.get("VALIGN_LLM_BASE_URL")
        api_key = os.environ.get("VALIGN_LLM_API_KEY")
        if not base_url or not api_key:
            raise RuntimeError(
                "Set VALIGN_LLM_BASE_URL and VALIGN_LLM_API_KEY for an OpenAI-compatible endpoint."
            )
        self.model = model
        self.reasoning_effort = thinking_level
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        if self.reasoning_effort:
            kwargs.setdefault("reasoning_effort", self.reasoning_effort)
        response = self._client.chat.completions.create(model=self.model, messages=messages, **kwargs)
        return response.model_dump()


def init_client(model: str, thinking_level: str | None = None, timeout: float = 3600) -> ChatClient:
    return ChatClient(model, thinking_level=thinking_level, timeout=timeout)

"""Minimal OpenAI-compatible DeepSeek policy. No agent framework owns the control loop."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class DeepSeekPolicy:
    def __init__(self, model: str = "deepseek-chat", base_url: str = "https://api.deepseek.com/v1", temperature: float = 0.2) -> None:
        # VS Code users may fill queryforge_v2/local_settings.py instead of
        # exporting a key in the terminal. Environment remains supported for
        # CI/non-interactive runs and takes precedence.
        try:
            from .local_settings import DEEPSEEK_API_KEY as local_key
        except ImportError:
            local_key = ""
        self.api_key = os.environ.get("DEEPSEEK_API_KEY") or local_key
        if not self.api_key:
            raise RuntimeError("Fill DEEPSEEK_API_KEY in queryforge_v2/local_settings.py (preferred for VS Code) or set the environment variable.")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.temperature = temperature

    def next_action(self, messages: list[dict[str, Any]]) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 512,
            # DeepSeek supports OpenAI-compatible JSON mode. The system prompt also
            # contains the word JSON, which this API requires for this mode.
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        request = urllib.request.Request(self.url, data=payload, headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                value = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepSeek HTTP {error.code}: {detail}") from error
        return value["choices"][0]["message"].get("content") or ""

"""Unified LLM client supporting OpenAI-compatible APIs and offline deterministic Mock mode."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from datascope.core.config import Settings, get_settings


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    mode: str


class LLMClient:
    """Adapter for OpenAI-compatible chat models with seamless offline Mock fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: Any = None
        if self.is_live_mode:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
            )

    @property
    def is_live_mode(self) -> bool:
        return self.settings.llm_mode == "openai" and bool(self.settings.llm_api_key.strip())

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        fallback_content: str = "",
    ) -> LLMResponse:
        start = time.perf_counter()
        if not self.is_live_mode:
            latency_ms = (time.perf_counter() - start) * 1000
            prompt_tokens = max(20, (len(system_prompt) + len(user_prompt)) // 3)
            completion_tokens = max(15, len(fallback_content) // 3)
            return LLMResponse(
                content=fallback_content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round(latency_ms, 2),
                mode="mock",
            )

        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = self._client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or fallback_content
            usage = getattr(resp, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            latency_ms = (time.perf_counter() - start) * 1000
            return LLMResponse(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round(latency_ms, 2),
                mode="openai",
            )
        except Exception:
            # Resilient fallback so transient LLM API outage does not crash troubleshooting
            latency_ms = (time.perf_counter() - start) * 1000
            return LLMResponse(
                content=fallback_content,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=round(latency_ms, 2),
                mode="fallback",
            )

    def parse_json_safe(self, text: str) -> dict[str, Any] | None:
        cleaned = text.strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

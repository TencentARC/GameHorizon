"""OpenAI-compatible vision client for multiple-choice evaluation.

Set ``OPENAI_BASE_URL`` to the endpoint and ``OPENAI_API_KEY`` to the key.
Neither is hard-coded.
"""
from __future__ import annotations

import os
import time
from typing import Optional, Sequence

from gamehorizon_bench_offline.models.base import MCQ_SYSTEM, VLMClient

_RETRYABLE = ("429", "500", "502", "503", "504", "繁忙", "busy", "timeout", "Timeout", "overloaded")

_NO_TEMPERATURE_PREFIXES = ("claude-",)
_NO_TEMPERATURE_MODELS = {"gpt-5.5"}


def _supports_temperature(model: str) -> bool:
    m = model.lower()
    if m in _NO_TEMPERATURE_MODELS:
        return False
    return not any(m.startswith(p) for p in _NO_TEMPERATURE_PREFIXES)


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(p.get("text") or p.get("content") or "")
            elif isinstance(p, str):
                parts.append(p)
            else:
                parts.append(getattr(p, "text", "") or "")
        return "".join(parts)
    return str(content)


class OpenAICompatibleClient(VLMClient):
    """Chat-completions client. One request per question, frames as image URLs."""

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_frames: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        backoff: float = 6.0,
    ):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install openai") from e

        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not base_url:
            raise ValueError("Set OPENAI_BASE_URL to an OpenAI-compatible endpoint.")
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY.")

        self.name = model
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.max_frames = 8 if max_frames is None else max_frames
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(self, prompt: str, image_urls: Sequence[str]) -> str:
        content = [{"type": "text", "text": prompt}]
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})

        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": MCQ_SYSTEM},
                {"role": "user", "content": content},
            ],
            "timeout": self.timeout,
        }
        if self.temperature is not None and _supports_temperature(self.model):
            kwargs["temperature"] = self.temperature

        delay = self.backoff
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                if resp and resp.choices:
                    return _content_to_text(resp.choices[0].message.content)
                return ""
            except Exception as e:  # noqa: BLE001
                last_err = e
                msg = str(e)
                if "temperature" in kwargs and "temperature" in msg.lower():
                    kwargs.pop("temperature", None)
                    continue
                retryable = any(tok in msg for tok in _RETRYABLE)
                if attempt < self.max_retries and retryable:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        if last_err:
            raise last_err
        return ""

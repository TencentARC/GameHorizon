from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

from gamehorizon_bench_offline.tasks.base import letter, render_options

MCQ_SYSTEM = (
    "You are evaluating a game-playing agent's understanding. Answer the"
    " multiple-choice question by reasoning over the given frames (and any"
    " provided action/instruction context). Respond with ONLY the letter of"
    " the single best option (e.g. 'B'). Do not add any other text."
)


@dataclass
class MCQResponse:
    choice_index: Optional[int]
    raw_text: str
    model: str
    ok: bool = True
    error: Optional[str] = None

    @property
    def choice_letter(self) -> Optional[str]:
        return letter(self.choice_index) if self.choice_index is not None else None


_BOX_RE = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SPECIAL_RE = re.compile(r"<\|[^|]*\|>")


def _parse_plain(text: str, valid: set) -> Optional[int]:
    if not text:
        return None
    m = re.match(r"^\s*\(?([A-Z])[\).:]?\b", text.strip(), re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return ord(m.group(1).upper()) - ord("A")
    m = re.search(r"answer\s*(?:is|:)?\s*\(?([A-Z])\)?", text, re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return ord(m.group(1).upper()) - ord("A")
    found = [ch for ch in re.findall(r"\b([A-Z])\b", text.upper()) if ch in valid]
    if found:
        return ord(found[-1]) - ord("A")
    return None


def parse_choice(text: str, num_options: int) -> Optional[int]:
    """Extract a 0-based option index from a model's free-form reply (robust to
    GLM <|begin_of_box|> wrappers and <think> scratchpads)."""
    if not text:
        return None
    if not isinstance(text, str):
        text = str(text)
    valid = {letter(i) for i in range(num_options)}
    boxes = _BOX_RE.findall(text)
    if boxes:
        idx = _parse_plain(boxes[-1].strip(), valid)
        if idx is not None:
            return idx
    cleaned = _SPECIAL_RE.sub(" ", _THINK_RE.sub(" ", text))
    idx = _parse_plain(cleaned, valid)
    if idx is not None:
        return idx
    return _parse_plain(text, valid)


def build_mcq_prompt(question: str, options: Sequence[str], action_context: Optional[str] = None) -> str:
    parts = [question]
    if action_context:
        parts.append("\nPlayer action annotations for the frames:\n" + action_context)
    parts.append("\nOptions:\n" + render_options(options))
    parts.append("\nAnswer with only the letter of the best option.")
    return "\n".join(parts)


class VLMClient(ABC):
    name: str = "vlm"
    max_frames: int = 30

    @abstractmethod
    def complete(self, prompt: str, image_urls: Sequence[str]) -> str:
        ...

    def answer_mcq(
        self, question: str, options: Sequence[str], image_urls: Sequence[str],
        action_context: Optional[str] = None,
    ) -> MCQResponse:
        prompt = build_mcq_prompt(question, options, action_context)
        try:
            raw = self.complete(prompt, image_urls)
        except Exception as e:  # noqa: BLE001
            return MCQResponse(None, "", self.name, ok=False, error=str(e)[:300])
        return MCQResponse(parse_choice(raw, len(options)), raw, self.name)


class MockClient(VLMClient):
    def __init__(self, strategy: str = "random", seed: int = 0):
        self.name = f"mock-{strategy}"
        self.strategy = strategy
        self.max_frames = 30
        self._rng = random.Random(seed)

    def complete(self, prompt: str, image_urls: Sequence[str]) -> str:  # pragma: no cover
        raise NotImplementedError("MockClient overrides answer_mcq directly")

    def answer_mcq(
        self, question: str, options: Sequence[str], image_urls: Sequence[str],
        action_context: Optional[str] = None, answer_index: Optional[int] = None,
    ) -> MCQResponse:
        n = len(options)
        if self.strategy == "first":
            idx = 0
        elif self.strategy == "always_correct":
            idx = answer_index if answer_index is not None else 0
        else:
            idx = self._rng.randrange(n)
        return MCQResponse(idx, letter(idx), self.name)

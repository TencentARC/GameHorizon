"""Benchmark item model + MCQ helpers for the multi-game 3A benchmark.

Key difference from the old (VPT) base: a FrameSource points at a VIDEO-TIME span
of one long video, not a per-scene frame index range. The concrete number of
frames fed to a model is still decided at eval time (per model's budget) by
uniformly sampling K timestamps in [start_time_s, end_time_s] and decoding them
from the video — so items stay model-agnostic and eval never re-reads the 2.87GB
annotations.
"""
from __future__ import annotations

import json
import random
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence


@dataclass
class FrameSource:
    """A contiguous video-time span within one gameplay video.

    start_time_s/end_time_s are playback seconds (already anchored via the
    video's creation_time). start_pos/end_pos are kept for reference/repro
    (positions into the scene's annotation frame list)."""

    game: str
    scene_name: str
    video_path: str
    start_time_s: float
    end_time_s: float
    start_pos: int = 0
    end_pos: int = 0

    def sample_times(self, k: int) -> List[float]:
        """K playback timestamps uniformly spanning the span (both ends aligned)."""
        if k <= 0:
            return []
        if k == 1:
            return [(self.start_time_s + self.end_time_s) / 2]
        step = (self.end_time_s - self.start_time_s) / (k - 1)
        return [round(self.start_time_s + i * step, 3) for i in range(k)]


@dataclass
class BenchItem:
    """One multiple-choice benchmark question."""

    task: str
    level: str
    game: str
    scene_name: str
    question: str
    options: List[str]
    answer_index: int
    frame_sources: List[FrameSource] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def answer_letter(self) -> str:
        return letter(self.answer_index)

    @property
    def answer_text(self) -> str:
        return self.options[self.answer_index]

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "BenchItem":
        fs = [FrameSource(**f) for f in d.get("frame_sources", [])]
        d = {**d, "frame_sources": fs}
        return cls(**d)


def frame_source_for(scene, start_pos: int, end_pos: int) -> FrameSource:
    """Build a FrameSource for a scene position span, converting to video time."""
    f0 = scene.frames[start_pos]
    f1 = scene.frames[end_pos]
    return FrameSource(
        game=scene.game,
        scene_name=scene.scene_name,
        video_path=scene.video_path,
        start_time_s=round(scene.video_time(f0), 3),
        end_time_s=round(scene.video_time(f1), 3),
        start_pos=start_pos,
        end_pos=end_pos,
    )


def letter(index: int) -> str:
    return chr(ord("A") + index)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def sample_distractors(
    pool: Sequence[str], correct: str, k: int, rng: random.Random
) -> List[str]:
    """Pick k distinct distractors from pool, excluding the correct answer."""
    seen = {_norm(correct)}
    candidates: List[str] = []
    for text in pool:
        n = _norm(text)
        if n in seen:
            continue
        seen.add(n)
        candidates.append(text)
    rng.shuffle(candidates)
    return candidates[:k]


def length_matched_distractors(
    pool: Sequence[str], correct: str, k: int, rng: random.Random,
    length_fn: Callable[[str], int],
) -> List[str]:
    """Pick k distractors whose length is closest to the correct answer, so
    length is not a giveaway; ties broken randomly."""
    correct_len = length_fn(correct)
    seen = {_norm(correct)}
    candidates: List[str] = []
    for text in pool:
        n = _norm(text)
        if n in seen:
            continue
        seen.add(n)
        candidates.append(text)
    candidates.sort(key=lambda t: (abs(length_fn(t) - correct_len), rng.random()))
    return candidates[:k]


def build_mcq(correct: str, distractors: Sequence[str], rng: random.Random):
    """Combine correct + distractors and shuffle. Returns (options, answer_index)."""
    options = [correct, *distractors]
    rng.shuffle(options)
    return options, options.index(correct)


def render_options(options: Sequence[str]) -> str:
    return "\n".join(f"{letter(i)}. {opt}" for i, opt in enumerate(options))


def save_items(items: Sequence[BenchItem], path: str) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    return str(out)


def load_items(path: str) -> List[BenchItem]:
    items: List[BenchItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(BenchItem.from_dict(json.loads(line)))
    return items


def missing_videos(items: Sequence[BenchItem]) -> List[str]:
    paths = {source.video_path for item in items for source in item.frame_sources}
    return sorted(p for p in paths if not Path(p).is_file())


def apply_video_root(items: Sequence[BenchItem], root: Optional[str]) -> List[BenchItem]:
    """Join a dataset root onto relative video paths. Absolute paths are left as-is."""
    if not root:
        return list(items)
    base = Path(root)
    for item in items:
        for source in item.frame_sources:
            path = Path(source.video_path)
            if not path.is_absolute():
                source.video_path = str(base / path)
    return list(items)

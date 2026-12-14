"""Data model for the multi-game 3A benchmark.

Differs from the old single-game (Minecraft VPT) schema in two key ways:
  * a Scene is a TIME INTERVAL inside one long 60fps video (not a per-scene clip
    with on-disk frames); frames are decoded on demand from the video by
    ABSOLUTE timestamp, so the Scene carries the video path + its start epoch.
  * only L1/L2 instructions exist (no L3); actions come from keyboard_events
    (press/release) + raw_mouse_events (dx/dy/button_flag_names).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class InstructionLevel(str, Enum):
    """Annotation granularities present in the final corpus (no L3)."""

    L1 = "level_1"  # fine-grained primitive instruction
    L2 = "level_2"  # sustained mid-level goal

    @property
    def field_name(self) -> str:
        return f"{self.value}_instruction"


@dataclass
class KeyEvent:
    timestamp_ns: int
    event_type: str  # "press" | "release"
    key_name: str
    vk: Optional[int] = None


@dataclass
class RawMouseEvent:
    timestamp_ns: int
    dx: int
    dy: int
    button_flag_names: List[str] = field(default_factory=list)


@dataclass
class FrameAnn:
    frame_index: int          # position within the SCENE (sub-sampled, not video frame no.)
    timestamp_ns: int         # absolute Unix-epoch ns; maps to video via scene.video_time()
    width: int
    height: int
    next_frame_timestamp_ns: Optional[int] = None
    keyboard_events: List[KeyEvent] = field(default_factory=list)
    raw_mouse_events: List[RawMouseEvent] = field(default_factory=list)
    mouse_events: List[Dict[str, Any]] = field(default_factory=list)
    instructions: Dict[InstructionLevel, Optional[str]] = field(default_factory=dict)

    def instruction(self, level: InstructionLevel) -> Optional[str]:
        return self.instructions.get(level)

    @property
    def has_action(self) -> bool:
        return bool(self.keyboard_events or self.raw_mouse_events)


@dataclass
class Scene:
    scene_name: str
    game: str                 # canonical (annotation) game name
    clip: str                 # video clip basename
    frames: List[FrameAnn]
    video_path: str
    video_start_epoch: float  # seconds; video t=0 == this Unix epoch (from creation_time)
    interval_start_ns: int = 0
    interval_end_ns: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def fps(self) -> float:
        """Effective annotation sample rate (frames span / seconds); ~16-18."""
        if len(self.frames) < 2:
            return 0.0
        span = (self.frames[-1].timestamp_ns - self.frames[0].timestamp_ns) / 1e9
        return (len(self.frames) - 1) / span if span > 0 else 0.0

    @property
    def duration_s(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return (self.frames[-1].timestamp_ns - self.frames[0].timestamp_ns) / 1e9

    def video_time(self, frame: FrameAnn) -> float:
        """Playback position (seconds) of a frame in its source video."""
        return frame.timestamp_ns / 1e9 - self.video_start_epoch

    def instructions(self, level: InstructionLevel) -> List[Optional[str]]:
        return [f.instruction(level) for f in self.frames]

    def distinct_instructions(self, level: InstructionLevel) -> List[str]:
        seen: List[str] = []
        seen_set = set()
        for f in self.frames:
            v = f.instruction(level)
            if v is not None and v not in seen_set:
                seen_set.add(v)
                seen.append(v)
        return seen

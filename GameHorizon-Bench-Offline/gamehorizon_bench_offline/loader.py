"""Load scenes for the multi-game 3A benchmark from merged_index.json.

Each index entry gives a scene's annotation json + gameplay video. Frames are
parsed from the json; the video's start epoch (for timestamp->playback mapping)
is read once per video from its ffprobe creation_time tag and cached.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from gamehorizon_bench_offline.games import MERGED_INDEX
from gamehorizon_bench_offline.schema import (
    FrameAnn,
    InstructionLevel,
    KeyEvent,
    RawMouseEvent,
    Scene,
)

_CREATION_EPOCH_CACHE: Dict[str, float] = {}


def video_start_epoch(video_path: Union[str, Path]) -> float:
    """Seconds since epoch of the video's first frame (ffprobe creation_time).

    This is the anchor for `video_time = timestamp_ns/1e9 - epoch`, validated on
    all 290 scenes (0 <= pos_start < pos_end <= duration)."""
    key = str(video_path)
    if key in _CREATION_EPOCH_CACHE:
        return _CREATION_EPOCH_CACHE[key]
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
           "-of", "default=nw=1:nk=1", key]
    ct = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    if not ct:
        raise ValueError(f"no creation_time in {key}")
    epoch = dt.datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp()
    _CREATION_EPOCH_CACHE[key] = epoch
    return epoch


import re as _re

# Source-annotation contamination appears as junk appended AFTER a valid English
# instruction. Observed classes:
#   1. Chinese "说明：/说明:" ("note:") + page/overlay text (browser msgs, worksheets)
#   2. model repeat-loops / hallucinations joined by underscores
#      (e.g. "...overlay.ofturn_off_indicator_light_green_light_...") up to 280k chars
#   3. leaked raw message structure ("[{'type': 'text', ...")
# In every case the valid instruction precedes the junk, so we find the earliest
# junk marker and truncate back to the last sentence boundary before it.
_CONTAM_MARKERS = ("说明：", "说明:", "[{'", '[{"')
_UNDERSCORE_JUNK = _re.compile(r"[A-Za-z]+_[A-Za-z]+_")  # 3+ underscore-joined tokens
_TAG_RE = _re.compile(r"<[^>]+>")


def clean_instruction(text):
    """Strip appended overlay/repeat-loop/raw-JSON junk + stray HTML tags.

    Legitimate in-game Chinese (quoted UI/quest/item names, usually with an
    English gloss) is preserved — only the trailing junk is removed. Truncation
    falls back to the last sentence boundary so no glued fragment remains."""
    if not text:
        return text
    cut = len(text)
    for m in _CONTAM_MARKERS:
        i = text.find(m)
        if i != -1:
            cut = min(cut, i)
    m = _UNDERSCORE_JUNK.search(text)
    if m:
        cut = min(cut, m.start())
    if cut < len(text):
        head = text[:cut]
        dot = head.rfind(".")
        if dot >= 20:  # keep the last complete sentence, drop the glued junk word
            head = head[: dot + 1]
        text = head
    text = _TAG_RE.sub("", text)
    return text.strip()


def _parse_key_event(raw: Dict[str, Any]) -> KeyEvent:
    return KeyEvent(
        timestamp_ns=int(raw.get("timestamp_ns", 0)),
        event_type=str(raw.get("event_type", "")),
        key_name=str(raw.get("key_name", "")),
        vk=raw.get("vk"),
    )


def _parse_raw_mouse(raw: Dict[str, Any]) -> RawMouseEvent:
    return RawMouseEvent(
        timestamp_ns=int(raw.get("timestamp_ns", 0)),
        dx=int(raw.get("dx", 0) or 0),
        dy=int(raw.get("dy", 0) or 0),
        button_flag_names=list(raw.get("button_flag_names", []) or []),
    )


def _parse_frame(raw: Dict[str, Any]) -> FrameAnn:
    instructions = {lvl: clean_instruction(raw.get(lvl.field_name)) for lvl in InstructionLevel}
    return FrameAnn(
        frame_index=int(raw.get("frame_index", 0)),
        timestamp_ns=int(raw.get("timestamp_ns", 0)),
        next_frame_timestamp_ns=raw.get("next_frame_timestamp_ns"),
        width=int(raw.get("width", 0)),
        height=int(raw.get("height", 0)),
        keyboard_events=[_parse_key_event(e) for e in raw.get("keyboard_events", [])],
        raw_mouse_events=[_parse_raw_mouse(m) for m in raw.get("raw_mouse_events", [])],
        mouse_events=list(raw.get("mouse_events", []) or []),
        instructions=instructions,
    )


def load_index(index_path: Union[str, Path, None] = None) -> List[Dict[str, Any]]:
    """Load scene entries. Relative paths are resolved against the dataset root,
    the parent of the annotations/ directory that holds merged_index.json."""
    path = Path(index_path) if index_path else MERGED_INDEX
    if path is None:
        raise ValueError("Set GAMEHORIZON_ANNOTATION_ROOT to the annotations directory.")
    path = Path(path)
    root = path.resolve().parent.parent
    scenes = json.loads(path.read_text(encoding="utf-8"))["scenes"]
    for entry in scenes:
        for key in ("annotation_path", "video_path"):
            value = entry.get(key)
            if value and not Path(value).is_absolute():
                entry[key] = str(root / value)
    return scenes


def load_scene(entry: Dict[str, Any], *, require_video: bool = True) -> Scene:
    """Load one scene from a merged_index entry into a video-backed Scene."""
    ann = Path(entry["annotation_path"])
    if not ann.exists():
        raise FileNotFoundError(f"annotation not found: {ann}")
    video = entry.get("video_path")
    if require_video and (not video or not Path(video).exists()):
        raise FileNotFoundError(f"video not found: {video}")

    data = json.loads(ann.read_text(encoding="utf-8"))
    frames = [_parse_frame(fr) for fr in data.get("frames", [])]
    frames.sort(key=lambda fr: fr.frame_index)

    epoch = video_start_epoch(video) if video else 0.0
    meta = {k: v for k, v in data.items() if k != "frames"}
    meta["source_model"] = entry.get("source_model")

    return Scene(
        scene_name=str(data.get("scene_name", entry.get("scene", ""))),
        game=entry["game"],
        clip=entry.get("clip", ""),
        frames=frames,
        video_path=str(video),
        video_start_epoch=epoch,
        interval_start_ns=int(data.get("interval_start_ns", 0)),
        interval_end_ns=int(data.get("interval_end_ns", 0)),
        meta=meta,
    )


def scene_key(entry: Dict[str, Any]) -> str:
    return f"{entry['game']}/{entry['clip']}/{entry['scene']}"


def load_clean_keys(clean_path: Union[str, Path]) -> List[str]:
    """Read a whitelist file (one 'game/clip/scene' per line) from data_check."""
    out: List[str] = []
    for line in Path(clean_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(s)
    return out

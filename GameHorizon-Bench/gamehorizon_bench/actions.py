"""Per-frame action decoding + verbalization for the multi-game 3A benchmark.

Adapted from the Minecraft-only version. New data supplies keyboard_events
(press/release) and raw_mouse_events (dx/dy + button_flag_names), so we use the
press/release carry-forward path (no VPT keys_held). Keybinds are per-game and
loaded from an external directory via the games.py mapping.

NOTE: CAMERA_DEADZONE / CAMERA_PHASE_MIN were calibrated on VPT 20fps raw pixel
deltas. The final corpus is multi-game at a ~16-18fps annotation rate with
different mouse-delta distributions, so these thresholds are RECALIBRATED
per-corpus (see data_stats/mouse_calibration) rather than trusted as-is.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from gamehorizon_bench.games import GAME_TO_KEYBIND, camera_config, keybind_path
from gamehorizon_bench.schema import FrameAnn, Scene

# Fallback thresholds; per-game values come from games.CAMERA_CONFIG and are
# threaded through the functions below (see camera_thresholds()).
CAMERA_DEADZONE = 14
CAMERA_PHASE_MIN = 78.0


def camera_thresholds(game: str) -> tuple:
    """(deadzone, phase_min) for a game, from the calibrated per-game config."""
    c = camera_config(game)
    return c["deadzone"], float(c["phase_min"])


def label_for(key: str, keybinds: Dict[str, str]) -> Optional[str]:
    """Human-readable label for a key/button, or None if it should be skipped
    (unknown key or explicitly null-mapped)."""
    if key in keybinds:
        return keybinds[key] or None
    return None


def _normalize_keybinds(raw: Dict) -> Dict[str, str]:
    """Accept either flat {KEY: label} or nested {bindings: {KEY: {...}}}; drop
    metadata keys starting with '_'. For nested entries, use the first
    candidate meaning as the label."""
    if isinstance(raw.get("bindings"), dict):
        out: Dict[str, str] = {}
        for k, v in raw["bindings"].items():
            if isinstance(v, dict):
                meanings = v.get("candidate_meanings") or []
                out[k] = meanings[0] if meanings else (v.get("label") or "")
            else:
                out[k] = v or ""
        return out
    return {k: (v or "") for k, v in raw.items() if not k.startswith("_")}


def load_keybinds(game: str, keybind_dir: Union[str, Path, None] = None) -> Dict[str, str]:
    """Load the key_name -> in-game action mapping for a game (empty if none)."""
    if game not in GAME_TO_KEYBIND:
        return {}
    path = keybind_path(game, keybind_dir)
    if not path.exists():
        return {}
    return _normalize_keybinds(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class ActionState:
    """The player's held inputs and camera motion at one frame."""

    frame_index: int
    keys_down: List[str] = field(default_factory=list)
    buttons_down: List[str] = field(default_factory=list)
    wheel: int = 0
    camera_dx: float = 0.0
    camera_dy: float = 0.0

    def is_idle(self, deadzone: float = CAMERA_DEADZONE) -> bool:
        return (
            not self.keys_down and not self.buttons_down and self.wheel == 0
            and abs(self.camera_dx) <= deadzone
            and abs(self.camera_dy) <= deadzone
        )


@dataclass
class ActionPhase:
    """A maximal run of consecutive frames with a stable held-input signature."""

    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    actions: List[str]
    camera: str
    cam_dx: float = 0.0
    cam_dy: float = 0.0

    @property
    def cam_magnitude(self) -> float:
        return (self.cam_dx * self.cam_dx + self.cam_dy * self.cam_dy) ** 0.5

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame + 1

    def label(self) -> str:
        parts = list(self.actions)
        if self.camera:
            parts.append(self.camera)
        return ", ".join(parts) if parts else "Idle"


def _button_base(flag: str) -> str:
    if flag.endswith("_UP"):
        return flag[: -len("_UP")] + "_DOWN"
    return flag


def decode_action_states(scene: Scene) -> List[ActionState]:
    """Per-frame held keys/buttons + camera motion from press/release +
    raw_mouse_events. Presses/releases are carried forward frame to frame."""
    keys_down: set = set()
    buttons_down: set = set()
    states: List[ActionState] = []

    for fr in scene.frames:
        for e in sorted(fr.keyboard_events, key=lambda x: x.timestamp_ns):
            if e.event_type == "press":
                keys_down.add(e.key_name)
            elif e.event_type == "release":
                keys_down.discard(e.key_name)

        cam_dx = cam_dy = 0.0
        wheel = 0
        for m in sorted(fr.raw_mouse_events, key=lambda x: x.timestamp_ns):
            cam_dx += m.dx
            cam_dy += m.dy
            for flag in m.button_flag_names:
                if flag.endswith("_DOWN"):
                    buttons_down.add(flag)
                elif flag.endswith("_UP"):
                    buttons_down.discard(_button_base(flag))
                elif "WHEEL" in flag:
                    wheel += 1

        states.append(ActionState(
            frame_index=fr.frame_index,
            keys_down=sorted(keys_down),
            buttons_down=sorted(buttons_down),
            wheel=wheel,
            camera_dx=cam_dx,
            camera_dy=cam_dy,
        ))
    return states


def describe_camera(dx: float, dy: float, deadzone: float = CAMERA_DEADZONE) -> str:
    """Verbalize camera motion. dx>0 turn right, dy>0 look up (annotation convention)."""
    parts = []
    if dx > deadzone:
        parts.append("turn camera right")
    elif dx < -deadzone:
        parts.append("turn camera left")
    if dy > deadzone:
        parts.append("look up")
    elif dy < -deadzone:
        parts.append("look down")
    return " and ".join(parts)


def humanize_state(state: ActionState, keybinds: Dict[str, str],
                   deadzone: float = CAMERA_DEADZONE) -> str:
    parts: List[str] = []
    seen: set = set()
    for k in state.keys_down + state.buttons_down:
        label = label_for(k, keybinds)
        if label and label not in seen:
            seen.add(label)
            parts.append(label)
    if state.wheel:
        parts.append(keybinds.get("RI_MOUSE_WHEEL", "Cycle"))
    cam = describe_camera(state.camera_dx, state.camera_dy, deadzone)
    if cam:
        parts.append(cam)
    return ", ".join(parts) if parts else "No action (idle)"


def _held_labels(state: ActionState, keybinds: Dict[str, str]) -> List[str]:
    labels: List[str] = []
    seen: set = set()
    for k in state.keys_down + state.buttons_down:
        label = label_for(k, keybinds)
        if label and label not in seen:
            seen.add(label)
            labels.append(label)
    if state.wheel:
        labels.append(keybinds.get("RI_MOUSE_WHEEL", "Cycle"))
    return labels


def segment_action_phases(
    states: Sequence[ActionState],
    keybinds: Dict[str, str],
    fps: float,
    min_frames: int = 2,
    deadzone: float = CAMERA_DEADZONE,
) -> List[ActionPhase]:
    """Split an ordered ActionState sequence into stable-signature phases."""
    if not states:
        return []
    fps = fps if fps and fps > 0 else 1.0
    base = states[0].frame_index

    runs: List[List[ActionState]] = []
    prev_sig = None
    for st in states:
        sig = tuple(sorted(_held_labels(st, keybinds)))
        if sig != prev_sig:
            runs.append([st])
            prev_sig = sig
        else:
            runs[-1].append(st)

    merged: List[List[ActionState]] = []
    for run in runs:
        if merged and len(run) < min_frames:
            merged[-1].extend(run)
        else:
            merged.append(run)

    phases: List[ActionPhase] = []
    for run in merged:
        cam_dx = sum(s.camera_dx for s in run)
        cam_dy = sum(s.camera_dy for s in run)
        phases.append(ActionPhase(
            start_frame=run[0].frame_index,
            end_frame=run[-1].frame_index,
            start_s=(run[0].frame_index - base) / fps,
            end_s=(run[-1].frame_index - base + 1) / fps,
            actions=_held_labels(run[0], keybinds),
            camera=describe_camera(cam_dx, cam_dy, deadzone),
            cam_dx=cam_dx,
            cam_dy=cam_dy,
        ))
    return phases


def format_phases(phases: Sequence[ActionPhase]) -> str:
    return "\n".join(f"[{p.start_s:.1f}-{p.end_s:.1f}s] {p.label()}" for p in phases)


def compact_action_tokens(
    phases: Sequence[ActionPhase],
    camera_min: float = CAMERA_PHASE_MIN,
    deadzone: float = CAMERA_DEADZONE,
) -> List[str]:
    """Ordered compact action tokens; coalesce camera-only jitter, drop weak
    camera segments, collapse adjacent duplicates."""
    merged: List = []
    for p in phases:
        if p.actions:
            merged.append(("act", " + ".join(p.actions)))
        else:
            if merged and merged[-1][0] == "cam":
                _, dx, dy = merged[-1]
                merged[-1] = ("cam", dx + p.cam_dx, dy + p.cam_dy)
            else:
                merged.append(("cam", p.cam_dx, p.cam_dy))

    tokens: List[str] = []
    for entry in merged:
        if entry[0] == "act":
            tok = entry[1]
        else:
            _, dx, dy = entry
            if (dx * dx + dy * dy) ** 0.5 < camera_min:
                continue
            tok = describe_camera(dx, dy, deadzone)
            if not tok:
                continue
        if tokens and tokens[-1] == tok:
            continue
        tokens.append(tok)
    return tokens


def compact_action_sequence(
    phases: Sequence[ActionPhase],
    max_tokens: int = 10,
    camera_min: float = CAMERA_PHASE_MIN,
    deadzone: float = CAMERA_DEADZONE,
) -> str:
    """Ordered, arrow-joined action sequence for a segment."""
    toks = compact_action_tokens(phases, camera_min=camera_min, deadzone=deadzone)
    if not toks:
        return "No action (idle)"
    if len(toks) > max_tokens:
        toks = toks[:max_tokens] + ["..."]
    return " -> ".join(toks)


def summarize_segment(
    states: Sequence[ActionState], keybinds: Dict[str, str], top_k: int = 6,
    deadzone: float = CAMERA_DEADZONE,
) -> str:
    held_counter: Counter = Counter()
    cam_counter: Counter = Counter()
    for st in states:
        for k in st.keys_down + st.buttons_down:
            label = label_for(k, keybinds)
            if label:
                held_counter[label] += 1
        cam = describe_camera(st.camera_dx, st.camera_dy, deadzone)
        for piece in cam.split(" and "):
            if piece:
                cam_counter[piece] += 1
    parts = [f"{label} (~{n}f)" for label, n in held_counter.most_common(top_k)]
    parts += [f"{label} x{n}" for label, n in cam_counter.most_common(2)]
    return ", ".join(parts) if parts else "Mostly idle / no inputs"

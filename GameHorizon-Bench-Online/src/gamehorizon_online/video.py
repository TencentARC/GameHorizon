"""Per-step action traces and in-frame annotations for evaluation videos."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap
from typing import Any, Mapping, Sequence

import av
import cv2
import numpy as np

BUTTON_ORDER = (
    "hotbar.1",
    "hotbar.2",
    "hotbar.3",
    "hotbar.4",
    "hotbar.5",
    "hotbar.6",
    "hotbar.7",
    "hotbar.8",
    "hotbar.9",
    "forward",
    "back",
    "left",
    "right",
    "sprint",
    "sneak",
    "jump",
    "attack",
    "use",
    "drop",
    "inventory",
)

STATUS_COLORS = {
    "PENDING": (244, 188, 66),
    "PASS": (72, 205, 115),
    "TIMEOUT": (235, 89, 74),
    "FAIL": (235, 89, 74),
    "ERROR": (220, 90, 220),
    "TERMINATED": (235, 125, 74),
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _first_number(value: Any) -> float:
    if isinstance(value, np.ndarray):
        return float(value.reshape(-1)[0]) if value.size else 0.0
    if isinstance(value, (list, tuple)):
        return _first_number(value[0]) if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _camera_pair(value: Any) -> tuple[float, float]:
    if isinstance(value, np.ndarray):
        flattened = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        flattened = np.asarray(value).reshape(-1).tolist()
    else:
        flattened = []
    # MineRL's raw env action order is [pitch, yaw].
    pitch = float(flattened[0]) if flattened else 0.0
    yaw = float(flattened[1]) if len(flattened) > 1 else 0.0
    return yaw, pitch


def normalize_action(action: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a JSON-safe action plus a stable human-readable summary."""

    action = action if isinstance(action, Mapping) else {}
    active = [
        name for name in BUTTON_ORDER if _first_number(action.get(name, 0)) != 0.0
    ]
    active.extend(
        sorted(
            name
            for name, value in action.items()
            if name not in BUTTON_ORDER
            and name not in {"camera", "voxels"}
            and _first_number(value) != 0.0
        )
    )
    yaw, pitch = _camera_pair(action.get("camera", (0.0, 0.0)))
    camera_active = abs(yaw) > 0.005 or abs(pitch) > 0.005
    button_summary = " + ".join(active)
    camera_summary = (
        f"camera(yaw={yaw:.1f}, pitch={pitch:.1f})" if camera_active else ""
    )
    summary = " | ".join(part for part in (button_summary, camera_summary) if part)
    return {
        "raw": _jsonable(
            {key: value for key, value in action.items() if key != "voxels"}
        ),
        "active_buttons": active,
        "camera": {"yaw": round(yaw, 4), "pitch": round(pitch, 4)},
        "noop": not active and not camera_active,
        "summary": summary or "NOOP",
    }


def write_step_trace(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.jsonl")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
    temporary.replace(output_path)


def _shade(
    frame: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    alpha: float,
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (8, 11, 16), -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)


def _put(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.42,
    color: tuple[int, int, int] = (245, 245, 245),
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _wrapped(text: str, width: int, lines: int = 2) -> list[str]:
    result = textwrap.wrap(str(text), width=width, break_long_words=False)
    if not result:
        return [""]
    result = result[:lines]
    if len(textwrap.wrap(str(text), width=width, break_long_words=False)) > lines:
        result[-1] = result[-1][:-3] + "..." if len(result[-1]) > 3 else "..."
    return result


def annotate_frame(
    source_frame: np.ndarray,
    trace_row: Mapping[str, Any],
    *,
    agent_label: str,
    relation_type: str,
    composition: str,
    evaluation_type: str,
) -> np.ndarray:
    """Burn one trace row into the corresponding RGB source frame."""

    frame = np.asarray(source_frame).copy()
    height, width = frame.shape[:2]
    _shade(frame, (0, 0), (width, 58), 0.72)
    _shade(frame, (0, height - 106), (width, height), 0.76)

    meta = f"{agent_label} | {str(relation_type).upper()} | {evaluation_type}"
    _put(frame, meta[:78], (10, 18), scale=0.42, thickness=1)
    _put(frame, composition[:76], (10, 42), scale=0.42, color=(196, 213, 238))

    status = str(trace_row.get("objective_status") or "PENDING").upper()
    color = STATUS_COLORS.get(status, STATUS_COLORS["PENDING"])
    badge_width = max(72, min(116, 18 + len(status) * 9))
    cv2.rectangle(frame, (width - badge_width - 8, 7), (width - 8, 31), color, -1)
    _put(
        frame,
        status,
        (width - badge_width, 24),
        scale=0.42,
        color=(255, 255, 255),
        thickness=1,
    )

    instruction = str(trace_row.get("instruction") or "")
    unordered = trace_row.get("instructions") or []
    instruction_label = "Instruction"
    if unordered:
        instruction_label = "Unordered objectives"
        instruction = " | ".join(str(item) for item in unordered)
    instruction_lines = _wrapped(
        f"{instruction_label}: {instruction}", width=82, lines=2
    )
    first_y = height - 84
    for offset, line in enumerate(instruction_lines):
        _put(frame, line, (10, first_y + offset * 18), scale=0.39)

    global_step = trace_row.get("global_step", 0)
    global_limit = trace_row.get("global_step_limit")
    stage_index = trace_row.get("stage_index", 1)
    stage_count = trace_row.get("stage_count", 1)
    stage_step = trace_row.get("stage_step", global_step)
    stage_limit = trace_row.get("stage_step_limit")
    step_text = f"Step {global_step}"
    if global_limit is not None:
        step_text += f"/{global_limit}"
    if stage_index is None:
        step_text += " | Unordered rollout"
    else:
        step_text += f" | Stage {stage_index}/{stage_count}: {stage_step}"
        if stage_limit is not None:
            step_text += f"/{stage_limit}"
    transition = trace_row.get("transition_reason")
    if transition:
        step_text += f" | {transition}"
    _put(frame, step_text[:96], (10, height - 34), scale=0.38, color=(205, 220, 238))

    action = trace_row.get("action") or {}
    action_summary = str(action.get("summary") or "RESET / INITIAL OBSERVATION")
    _put(
        frame,
        f"Action: {action_summary}"[:98],
        (10, height - 12),
        scale=0.39,
        color=(255, 232, 170),
    )
    return frame


def final_result_frame(
    source_frame: np.ndarray, result: Mapping[str, Any]
) -> np.ndarray:
    frame = np.asarray(source_frame).copy()
    height, width = frame.shape[:2]
    overlay = np.full_like(frame, (8, 11, 16))
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, dst=frame)
    execution_ok = bool(result.get("execution_ok"))
    objective_passed = bool(result.get("objective_passed"))
    execution_text = "ROLLOUT OK" if execution_ok else "ROLLOUT ERROR"
    objective_text = "OBJECTIVE PASS" if objective_passed else "OBJECTIVE FAIL"
    color = STATUS_COLORS["PASS"] if objective_passed else STATUS_COLORS["FAIL"]
    _put(frame, execution_text, (42, 92), scale=0.9, color=(245, 245, 245), thickness=2)
    _put(frame, objective_text, (42, 145), scale=0.9, color=color, thickness=2)
    completed = result.get("completed_subtasks")
    total = result.get("total_subtasks")
    if completed is not None and total is not None:
        _put(
            frame,
            f"Completed objectives: {completed}/{total}",
            (42, 195),
            scale=0.62,
            color=(210, 222, 238),
            thickness=1,
        )
    stop_reason = str(result.get("stop_reason") or "N/A")
    _put(
        frame,
        f"Stop reason: {stop_reason}"[:76],
        (42, 235),
        scale=0.52,
        color=(210, 222, 238),
        thickness=1,
    )
    if result.get("error"):
        for index, line in enumerate(
            _wrapped(f"Error: {result['error']}", width=72, lines=2)
        ):
            _put(
                frame,
                line,
                (42, 275 + index * 22),
                scale=0.44,
                color=STATUS_COLORS["ERROR"],
            )
    return frame


def save_annotated_video(
    frames: Sequence[np.ndarray],
    trace_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    fps: int,
    hold_seconds: float,
    agent_label: str,
    relation_type: str,
    composition: str,
    evaluation_type: str,
    final_result: Mapping[str, Any],
) -> None:
    if len(frames) != len(trace_rows):
        raise ValueError(
            f"frame/trace mismatch: {len(frames)} frames vs {len(trace_rows)} rows"
        )
    if not frames:
        raise ValueError(f"Cannot annotate empty video: {output_path}")
    hold_count = max(0, int(round(float(hold_seconds) * fps)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.mp4")
    with av.open(temporary, mode="w", format="mp4") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width = frames[0].shape[1]
        stream.height = frames[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        for source, row in zip(frames, trace_rows):
            frame = annotate_frame(
                source, row, agent_label=agent_label, relation_type=relation_type,
                composition=composition, evaluation_type=evaluation_type,
            )
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        card = final_result_frame(frame, final_result)
        for _ in range(hold_count):
            for packet in stream.encode(av.VideoFrame.from_ndarray(card, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    temporary.replace(output_path)

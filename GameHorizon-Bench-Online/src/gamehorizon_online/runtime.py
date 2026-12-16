"""Episode runners and scene validation extracted from the original benchmark."""

from __future__ import annotations
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import av
import cv2
import numpy as np
from .frame_buffer import DiskFrameBuffer

from .objectives import (
    ObjectiveTracker,
    FullTaskObjectiveTracker,
    equipped_item,
    inventory_count,
    player_position,
    resolve_full_task_objective_order,
)
from .video import normalize_action, save_annotated_video, write_step_trace


def _tracker_spec(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """Translate the original one-value predicates into the trajectory DSL."""
    kind = spec.get("kind")
    if kind == "event":
        return {
            "kind": "event_delta",
            "event": spec["event"],
            "target": spec["target"],
            "minimum": 1,
        }
    if kind == "inventory":
        return {"kind": "inventory_delta", "target": spec["target"], "minimum": 1}
    return spec


def _isolated_confirmed_state(info: Mapping[str, Any]) -> dict[str, Any]:
    """Build model-safe live state without objective-tracker truth."""
    inventory: list[dict[str, Any]] = []
    raw_inventory = info.get("inventory") or {}
    if isinstance(raw_inventory, Mapping):
        for slot, item in raw_inventory.items():
            if not isinstance(item, Mapping):
                continue
            item_type = str(item.get("type") or "").removeprefix("minecraft:")
            try:
                quantity = int(np.asarray(item.get("quantity", 0)).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                quantity = 0
            if item_type and item_type != "air" and (quantity > 0):
                inventory.append(
                    {"slot": str(slot), "item": item_type, "quantity": quantity}
                )
    return {
        "inventory": inventory,
        "equipped_mainhand": equipped_item(info),
        "player_position": [round(value, 2) for value in player_position(info)],
    }


def _save_video(frames: Sequence[np.ndarray], output_path: Path, fps: int) -> None:
    if not frames:
        raise ValueError(f"Cannot save empty video: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.mp4")
    with av.open(temporary, mode="w", format="mp4") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width = frames[0].shape[1]
        stream.height = frames[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    temporary.replace(output_path)


def _load_completed(path: Path) -> dict[str, dict]:
    completed: dict[str, dict] = {}
    if not path.is_file():
        return completed
    offset = 0
    for line_number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        start = offset
        offset += len(line)
        if not line.endswith(b"\n"):
            # A stopped worker can leave an uncommitted final record. Discard
            # that record before appending new results on resume.
            with path.open("r+b") as stream:
                stream.truncate(start)
            break
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        completed[str(item["case_key"])] = item
    return completed


def _append_jsonl(path: Path, item: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        stream.flush()


def _apply_case_pre_roll(case, env: Any, info: Mapping[str, Any]):
    """Apply configured camera/UI setup before video capture and scoring."""
    action_specs: list[Mapping[str, Any]] = []
    if case.target.objective is not None:
        action_specs.extend(({"forward": 0} for _ in range(200)))
    if case.pre_roll_camera is not None:
        action_specs.append({"camera": list(case.pre_roll_camera)})
    action_specs.extend(case.pre_roll_actions)
    for action_spec in action_specs:
        env_action = env.env.action_space.no_op(batch_shape=(1,))
        for name, value in action_spec.items():
            if name == "camera":
                env_action[name] = np.asarray(value, dtype=np.float32).reshape(1, 2)
            else:
                env_action[name] = np.asarray([value])
        agent_action = env.env_action_to_agent_action(env_action)
        _, _, _, _, info = env.step(agent_action)
    return info


def _run_case(
    case,
    *,
    env: Any,
    commands: Any,
    telemetry: Any,
    agent: Any,
    output_dir: Path,
    max_steps: int,
    fps: int,
    annotate_video: bool = False,
    annotation_hold_seconds: float = 2.0,
    agent_label: str = "Gemini R6",
    level2_task: str | None = None,
) -> dict:
    case_key = f"{case.composition}::{case.case_id}"
    case_dir = output_dir / case.case_id
    video_path = case_dir / "episode.mp4"
    annotated_video_path = case_dir / "episode_annotated.mp4"
    step_trace_path = case_dir / "step_trace.jsonl"
    frames = DiskFrameBuffer(case_dir)
    step_trace: list[dict[str, Any]] = []
    objective_spec = case.target.objective
    tracker = (
        ObjectiveTracker(_tracker_spec(objective_spec), landmarks=case.landmarks or {})
        if objective_spec is not None
        else None
    )
    objective_baseline = None
    objective_final = None
    objective_success = None
    objective_success_step = None
    error = None
    steps = 0
    terminated = False
    truncated = False
    started = time.monotonic()
    try:
        commands.commands = list(case.init_commands)
        _, info = env.reset()
        info = _apply_case_pre_roll(case, env, info)
        frames.append(np.asarray(info["pov"]).copy())
        agent.reset()
        begin_isolated_episode = getattr(agent, "begin_isolated_episode", None)
        if level2_task is not None and callable(begin_isolated_episode):
            try:
                begin_isolated_episode(
                    task=level2_task,
                    instruction=case.target.text,
                    observation=info["pov"],
                    confirmed_state=_isolated_confirmed_state(info),
                )
            except TypeError:
                begin_isolated_episode(task=level2_task)
        if tracker is not None:
            tracker.reset(info)
            objective_baseline = tracker.evidence
            objective_final = objective_baseline
            objective_success = False
        step_trace.append(
            {
                "schema_version": 1,
                "frame_index": 0,
                "event": "initial_observation",
                "global_step": 0,
                "global_step_limit": max_steps,
                "stage_index": 1,
                "stage_count": 1,
                "stage_step": 0,
                "stage_step_limit": max_steps,
                "instruction": case.target.text,
                "action": None,
                "objective_status": "PENDING",
                "objective_success": False,
                "transition_reason": None,
                "terminated": False,
                "truncated": False,
                "execution_error": None,
            }
        )
        for step in range(1, max_steps + 1):
            action = agent.forward(
                [info["pov"]],
                [case.target.text],
                verbos=False,
                need_crafting_table=False,
            )
            _, _, terminated, truncated, info = env.step(action)
            observe_state = getattr(agent, "observe_state", None)
            if callable(observe_state):
                observe_state(confirmed_state=_isolated_confirmed_state(info))
            steps = step
            frames.append(np.asarray(info["pov"]).copy())
            if tracker is not None:
                objective_success = tracker.update(info, telemetry.last_action)
                objective_final = tracker.evidence
                if objective_success and objective_success_step is None:
                    objective_success_step = step
            step_trace.append(
                {
                    "schema_version": 1,
                    "frame_index": len(frames) - 1,
                    "event": "step",
                    "global_step": step,
                    "global_step_limit": max_steps,
                    "stage_index": 1,
                    "stage_count": 1,
                    "stage_step": step,
                    "stage_step_limit": max_steps,
                    "instruction": case.target.text,
                    "action": normalize_action(telemetry.last_action),
                    "objective_status": "PASS" if objective_success else "PENDING",
                    "objective_success": bool(objective_success),
                    "transition_reason": None,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "execution_error": None,
                }
            )
            if terminated or truncated:
                break
    except Exception as exc:
        error = _error_text(exc, agent)
    finally:
        stop_reason = (
            "execution_error"
            if error
            else (
                "objective_success"
                if objective_success
                else (
                    "environment_terminated"
                    if terminated or truncated
                    else "stage_timeout"
                )
            )
        )
        finish_stage = getattr(agent, "finish_stage", None)
        if callable(finish_stage) and level2_task is not None and frames:
            finish_stage(
                instruction=case.target.text,
                stage_index=1,
                completed=bool(objective_success),
                transition_reason=stop_reason,
                stage_steps=steps,
                confirmed_state=(
                    _isolated_confirmed_state(info) if "info" in locals() else {}
                ),
            )
        if step_trace:
            final_row = step_trace[-1]
            final_row["transition_reason"] = stop_reason
            if error:
                final_row["objective_status"] = "ERROR"
                final_row["execution_error"] = error
            elif objective_success:
                final_row["objective_status"] = "PASS"
            elif terminated or truncated:
                final_row["objective_status"] = "TERMINATED"
            else:
                final_row["objective_status"] = "TIMEOUT"
        if frames:
            try:
                _save_video(frames, video_path, fps)
            except Exception as exc:
                video_path = None
                suffix = f"video save failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix
        else:
            video_path = None
        if annotate_video and frames:
            try:
                write_step_trace(step_trace, step_trace_path)
                save_annotated_video(
                    frames,
                    step_trace,
                    annotated_video_path,
                    fps=fps,
                    hold_seconds=annotation_hold_seconds,
                    agent_label=agent_label,
                    relation_type=case.relation_type or "unknown",
                    composition=case.composition,
                    evaluation_type="isolated_subtask",
                    final_result={
                        "execution_ok": error is None,
                        "objective_passed": objective_success is True,
                        "completed_subtasks": int(objective_success is True),
                        "total_subtasks": 1,
                        "stop_reason": stop_reason,
                        "error": error,
                    },
                )
            except Exception as exc:
                annotated_video_path = None
                step_trace_path = None
                suffix = f"annotation save failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix
        else:
            annotated_video_path = None
            step_trace_path = None
    frames.close()
    evidence = None
    if tracker is not None:
        evidence = dict(tracker.evidence)
        evidence["baseline"] = objective_baseline
        evidence["success_step"] = objective_success_step
    return {
        "case_key": case_key,
        "composition": case.composition,
        "case_id": case.case_id,
        "subtask_index": case.index,
        "target_name": case.target.name,
        "target_text": case.target.text,
        "previous_operator": case.previous_operator,
        "prerequisites_assumed_successful": list(case.prerequisites),
        "base_init_command_count": len(case.base_init_commands),
        "prerequisite_command_count": len(case.prerequisite_success_commands),
        "steps": steps,
        "frame_count": len(frames),
        "objective_evidence": evidence,
        "error": error,
        "video": str(video_path.resolve()) if video_path is not None else None,
        "annotated_video": (
            str(annotated_video_path.resolve())
            if annotated_video_path is not None
            else None
        ),
        "step_trace": (
            str(step_trace_path.resolve()) if step_trace_path is not None else None
        ),
        "video_annotation": {
            "enabled": bool(annotate_video),
            "layout": "in_frame_overlay",
            "hold_seconds": float(annotation_hold_seconds),
            "trace_schema_version": 1,
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _telemetry_voxel_range(
    landmarks: Mapping[str, Mapping[str, Sequence[float]]] | None,
) -> tuple[int, int, int, int, int, int]:
    """Request only the voxel volume covered by configured objective landmarks."""
    if not landmarks:
        return (-12, 12, -3, 6, -12, 12)
    minima = [
        min((float(bounds["min"][axis]) for bounds in landmarks.values()))
        for axis in range(3)
    ]
    maxima = [
        max((float(bounds["max"][axis]) for bounds in landmarks.values()))
        for axis in range(3)
    ]
    integer_minima = [math.floor(value) for value in minima]
    integer_maxima = [math.ceil(value) for value in maxima]
    for axis in range(3):
        if integer_maxima[axis] <= integer_minima[axis]:
            integer_maxima[axis] = integer_minima[axis] + 1
    return (
        integer_minima[0],
        integer_maxima[0],
        integer_minima[1],
        integer_maxima[1],
        integer_minima[2],
        integer_maxima[2],
    )


def _objective_uses_voxels(spec: Mapping[str, Any] | None) -> bool:
    if not spec:
        return False
    if spec.get("kind") in {"all", "any"}:
        return any(
            (_objective_uses_voxels(child) for child in spec.get("conditions", []))
        )
    return spec.get("kind") == "voxel_count"


def _rollout_voxel_range(
    spec: Mapping[str, Any] | None,
) -> tuple[int, int, int, int, int, int]:
    return (
        (-12, 12, -3, 6, -12, 12)
        if _objective_uses_voxels(spec)
        else (0, 1, 0, 1, 0, 1)
    )


def _full_task_voxel_range(case) -> tuple[int, int, int, int, int, int]:
    return (
        (-12, 12, -3, 6, -12, 12)
        if any((_objective_uses_voxels(target.objective) for target in case.targets))
        else (0, 1, 0, 1, 0, 1)
    )


def _apply_full_task_pre_roll(case, env: Any, info: Mapping[str, Any]):
    """Settle schema-v2 reset commands without applying subtask-specific setup."""
    action_specs: list[Mapping[str, Any]] = [{"forward": 0} for _ in range(200)]
    if case.pre_roll_camera is not None:
        action_specs.append({"camera": list(case.pre_roll_camera)})
    for action_spec in action_specs:
        env_action = env.env.action_space.no_op(batch_shape=(1,))
        for name, value in action_spec.items():
            if name == "camera":
                env_action[name] = np.asarray(value, dtype=np.float32).reshape(1, 2)
            else:
                env_action[name] = np.asarray([value])
        agent_action = env.env_action_to_agent_action(env_action)
        _, _, _, _, info = env.step(agent_action)
    return info


def _clear_pending_full_task_actions(agent: Any) -> None:
    """Stop an action pattern without resetting durable agent state."""
    for attribute in ("actions", "_queue"):
        pending = getattr(agent, attribute, None)
        if hasattr(pending, "clear"):
            pending.clear()
        elif pending:
            setattr(agent, attribute, [])


def _begin_full_task_episode(agent: Any, case: Any, info: Mapping[str, Any]) -> None:
    """Initialize one persistent episode after the sole environment reset."""
    _clear_pending_full_task_actions(agent)
    begin_episode = getattr(agent, "begin_episode", None)
    if callable(begin_episode):
        begin_episode(
            task=case.level2_text,
            relation_type=case.relation_type,
            stage_count=len(case.targets),
            observation=info["pov"],
            confirmed_state=_confirmed_episode_state(info, None),
        )
        return
    reset = getattr(agent, "reset", None)
    if callable(reset):
        reset()


def _observe_full_task_agent_state(agent: Any, info: Mapping[str, Any]) -> None:
    """Refresh live trusted state while preserving the staged episode ledger."""
    observe_state = getattr(agent, "observe_state", None)
    if callable(observe_state):
        observe_state(confirmed_state=_confirmed_episode_state(info, None))


def _begin_full_task_stage(
    agent: Any,
    target: Any,
    *,
    stage_index: int,
    stage_count: int,
    info: Mapping[str, Any],
) -> None:
    """Perform a local stage transition; never call ``agent.reset()`` here."""
    _clear_pending_full_task_actions(agent)
    begin_stage = getattr(agent, "begin_stage", None)
    if callable(begin_stage):
        begin_stage(
            instruction=target.text,
            stage_index=stage_index,
            stage_count=stage_count,
            observation=info["pov"],
        )


def _confirmed_episode_state(
    info: Mapping[str, Any], objective_evidence: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Build the bounded scheduler ledger retained across Level-1 stages."""
    inventory: list[dict[str, Any]] = []
    raw_inventory = info.get("inventory") or {}
    if isinstance(raw_inventory, Mapping):
        for slot, item in raw_inventory.items():
            if not isinstance(item, Mapping):
                continue
            item_type = str(item.get("type") or "").removeprefix("minecraft:")
            try:
                quantity = int(np.asarray(item.get("quantity", 0)).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                quantity = 0
            if item_type and item_type != "air" and (quantity > 0):
                inventory.append(
                    {"slot": str(slot), "item": item_type, "quantity": quantity}
                )
    confirmed_objective: list[dict[str, Any]] = []
    if isinstance(objective_evidence, Mapping):
        for leaf in objective_evidence.get("leaves") or []:
            if not isinstance(leaf, Mapping) or not leaf.get("passed"):
                continue
            confirmed_objective.append(
                {
                    key: leaf[key]
                    for key in (
                        "kind",
                        "final",
                        "observed",
                        "progress",
                        "required",
                        "final_equipped_item",
                    )
                    if key in leaf
                }
            )
    return {
        "inventory": inventory,
        "equipped_mainhand": equipped_item(info),
        "player_position": [round(value, 2) for value in player_position(info)],
        "objective_confirmations": confirmed_objective,
    }


def _finish_full_task_stage(
    agent: Any,
    target: Any,
    *,
    stage_index: int,
    stage_evidence: Mapping[str, Any],
    info: Mapping[str, Any],
) -> None:
    finish_stage = getattr(agent, "finish_stage", None)
    if callable(finish_stage):
        finish_stage(
            instruction=target.text,
            stage_index=stage_index,
            completed=bool(stage_evidence.get("completed")),
            transition_reason=str(stage_evidence.get("transition_reason")),
            stage_steps=int(stage_evidence.get("stage_steps", 0)),
            confirmed_state=_confirmed_episode_state(
                info, stage_evidence.get("objective_evidence")
            ),
        )


FULL_TASK_PROTOCOL_VERSION = 2


def _unordered_instruction_text(case: Any) -> str:
    """Build the stable task text passed to every agent in unordered mode."""
    numbered = "\n".join(
        (f"{index}. {target.text}" for index, target in enumerate(case.targets, 1))
    )
    return f"Long-horizon instruction: {case.level2_text}\nUnordered instructions (complete all in any order):\n{numbered}"


def _begin_unordered_full_task_episode(
    agent: Any, case: Any, info: Mapping[str, Any], combined_instruction: str
) -> None:
    """Initialize an unordered policy phase without changing generic agents."""
    _clear_pending_full_task_actions(agent)
    begin_unordered = getattr(agent, "begin_unordered_episode", None)
    if callable(begin_unordered):
        begin_unordered(
            task=case.level2_text,
            instructions=tuple((target.text for target in case.targets)),
            combined_instruction=combined_instruction,
            relation_type=case.relation_type,
            observation=info["pov"],
            confirmed_state=_confirmed_episode_state(info, None),
        )
        return
    _begin_full_task_episode(agent, case, info)


def _run_any_order_full_task_case(
    case,
    *,
    env: Any,
    commands: Any,
    telemetry: Any,
    agent: Any,
    output_dir: Path,
    stage_max_steps: int,
    full_task_max_steps: int,
    objective_order_mode: str,
    fps: int,
    annotate_video: bool = False,
    annotation_hold_seconds: float = 2.0,
    agent_label: str = "Gemini R6",
) -> dict:
    """Run a thematic task as one policy phase with parallel objectives."""
    case_key = f"{case.composition}::{case.case_id}"
    case_dir = output_dir / case.case_id
    video_path = case_dir / "episode.mp4"
    annotated_video_path = case_dir / "episode_annotated.mp4"
    step_trace_path = case_dir / "step_trace.jsonl"
    instructions = [target.text for target in case.targets]
    combined_instruction = _unordered_instruction_text(case)
    frames = DiskFrameBuffer(case_dir)
    step_trace: list[dict[str, Any]] = []
    instruction_schedule = [
        {
            "phase": "unordered_rollout",
            "instructions": instructions,
            "combined_instruction": combined_instruction,
            "start_step": 1,
            "end_step": None,
            "steps": 0,
            "objective_completed": False,
            "transition_reason": None,
        }
    ]
    tracker = FullTaskObjectiveTracker(
        [
            {"name": target.name, "text": target.text, "objective": target.objective}
            for target in case.targets
        ],
        relation_type=case.relation_type,
        landmarks=case.landmarks or {},
        objective_order_mode=objective_order_mode,
    )
    if tracker.objective_order_mode != "any-order":
        raise ValueError("unordered runner requires effective any-order mode")
    error = None
    steps = 0
    success_step = None
    episode_stop_reason = None
    info: Mapping[str, Any] | None = None
    started = time.monotonic()
    try:
        commands.commands = list(case.init_commands)
        _, info = env.reset()
        info = _apply_full_task_pre_roll(case, env, info)
        frames.append(np.asarray(info["pov"]).copy())
        tracker.reset(info)
        _begin_unordered_full_task_episode(agent, case, info, combined_instruction)
        step_trace.append(
            {
                "schema_version": 2,
                "frame_index": 0,
                "event": "initial_observation",
                "global_step": 0,
                "global_step_limit": full_task_max_steps,
                "stage_index": None,
                "stage_count": None,
                "stage_step": None,
                "stage_step_limit": None,
                "instruction": case.level2_text,
                "instructions": instructions,
                "instruction_mode": "unordered_level1_set",
                "objective_order_mode": tracker.objective_order_mode,
                "action": None,
                "objective_status": "PENDING",
                "objective_success": False,
                "newly_completed_subtasks": [],
                "transition_reason": None,
                "terminated": False,
                "truncated": False,
                "execution_error": None,
            }
        )
        while steps < full_task_max_steps:
            action = agent.forward(
                [info["pov"]],
                [combined_instruction],
                verbos=False,
                need_crafting_table=False,
            )
            _, _, terminated, truncated, info = env.step(action)
            _observe_full_task_agent_state(agent, info)
            steps += 1
            frames.append(np.asarray(info["pov"]).copy())
            tracker.update(info, telemetry.last_action)
            newly_completed_subtasks = tracker.newly_completed_subtasks
            all_completed = tracker.passed
            step_trace.append(
                {
                    "schema_version": 2,
                    "frame_index": len(frames) - 1,
                    "event": "step",
                    "global_step": steps,
                    "global_step_limit": full_task_max_steps,
                    "stage_index": None,
                    "stage_count": None,
                    "stage_step": None,
                    "stage_step_limit": None,
                    "instruction": case.level2_text,
                    "instructions": instructions,
                    "instruction_mode": "unordered_level1_set",
                    "objective_order_mode": tracker.objective_order_mode,
                    "action": normalize_action(telemetry.last_action),
                    "objective_status": "PASS" if all_completed else "PENDING",
                    "objective_success": all_completed,
                    "newly_completed_subtasks": newly_completed_subtasks,
                    "transition_reason": None,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "execution_error": None,
                }
            )
            if all_completed:
                episode_stop_reason = "all_objectives_completed"
                break
            if terminated or truncated:
                episode_stop_reason = "environment_terminated"
                break
        if episode_stop_reason is None:
            episode_stop_reason = "global_budget_exhausted"
        if step_trace:
            step_trace[-1]["transition_reason"] = episode_stop_reason
            if not tracker.passed:
                step_trace[-1]["objective_status"] = (
                    "TERMINATED"
                    if episode_stop_reason == "environment_terminated"
                    else "FAIL"
                )
        tracker.finalize(reason=episode_stop_reason)
        if tracker.passed:
            success_step = max(
                (step for step in tracker.completion_steps if step is not None)
            )
    except Exception as exc:
        error = _error_text(exc, agent)
        episode_stop_reason = "execution_error"
        if tracker.initialized:
            tracker.finalize(reason="execution_error")
    finally:
        finish_episode = getattr(agent, "finish_episode", None)
        if callable(finish_episode):
            final_evidence = tracker.evidence if tracker.initialized else None
            finish_episode(
                completed=bool(tracker.passed),
                transition_reason=str(episode_stop_reason or "execution_error"),
                confirmed_state=(
                    _confirmed_episode_state(info, final_evidence)
                    if info is not None
                    else {}
                ),
            )
        instruction_schedule[0].update(
            {
                "end_step": steps,
                "steps": steps,
                "objective_completed": tracker.passed,
                "transition_reason": episode_stop_reason,
            }
        )
        if step_trace and error:
            step_trace[-1]["objective_status"] = "ERROR"
            step_trace[-1]["transition_reason"] = "execution_error"
            step_trace[-1]["execution_error"] = error
        if frames:
            try:
                _save_video(frames, video_path, fps)
            except Exception as exc:
                video_path = None
                suffix = f"video save failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix
        else:
            video_path = None
        if annotate_video and frames:
            try:
                current_evidence = tracker.evidence
                write_step_trace(step_trace, step_trace_path)
                save_annotated_video(
                    frames,
                    step_trace,
                    annotated_video_path,
                    fps=fps,
                    hold_seconds=annotation_hold_seconds,
                    agent_label=agent_label,
                    relation_type=case.relation_type,
                    composition=case.composition,
                    evaluation_type="full_task",
                    final_result={
                        "execution_ok": error is None,
                        "objective_passed": tracker.passed,
                        "completed_subtasks": current_evidence.get(
                            "completed_subtasks", 0
                        ),
                        "total_subtasks": current_evidence.get(
                            "total_subtasks", len(case.targets)
                        ),
                        "stop_reason": episode_stop_reason,
                        "error": error,
                    },
                )
            except Exception as exc:
                annotated_video_path = None
                step_trace_path = None
                suffix = f"annotation save failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix
        else:
            annotated_video_path = None
            step_trace_path = None
    frames.close()
    evidence = dict(tracker.evidence)
    evidence["success_step"] = success_step
    evidence["instruction_schedule"] = instruction_schedule
    evidence["episode_stop_reason"] = episode_stop_reason
    evidence["protocol_version"] = FULL_TASK_PROTOCOL_VERSION
    return {
        "case_key": case_key,
        "evaluation_type": "full_task",
        "composition": case.composition,
        "case_id": case.case_id,
        "target_name": "full_task",
        "target_text": case.level2_text,
        "protocol_version": FULL_TASK_PROTOCOL_VERSION,
        "instruction_mode": "unordered_level1_set",
        "requested_objective_order_mode": tracker.requested_objective_order_mode,
        "objective_order_mode": tracker.objective_order_mode,
        "stage_max_steps": None,
        "legacy_stage_max_steps": stage_max_steps,
        "full_task_max_steps": full_task_max_steps,
        "instructions": instructions,
        "combined_instruction": combined_instruction,
        "instruction_schedule": instruction_schedule,
        "episode_stop_reason": episode_stop_reason,
        "relation_type": case.relation_type,
        "subtask_count": len(case.targets),
        "base_init_command_count": len(case.base_init_commands),
        "prerequisite_command_count": 0,
        "steps": steps,
        "frame_count": len(frames),
        "objective_evidence": evidence,
        "error": error,
        "video": str(video_path.resolve()) if video_path is not None else None,
        "annotated_video": (
            str(annotated_video_path.resolve())
            if annotated_video_path is not None
            else None
        ),
        "step_trace": (
            str(step_trace_path.resolve()) if step_trace_path is not None else None
        ),
        "video_annotation": {
            "enabled": bool(annotate_video),
            "layout": "in_frame_overlay",
            "hold_seconds": float(annotation_hold_seconds),
            "trace_schema_version": 2,
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "finished_at": datetime.now().astimezone().isoformat(),
    }


def _run_full_task_case(
    case,
    *,
    env: Any,
    commands: Any,
    telemetry: Any,
    agent: Any,
    output_dir: Path,
    stage_max_steps: int,
    full_task_max_steps: int,
    objective_order_mode: str = "relation-aware",
    fps: int,
    annotate_video: bool = False,
    annotation_hold_seconds: float = 2.0,
    agent_label: str = "Gemini R6",
) -> dict:
    effective_order = resolve_full_task_objective_order(
        objective_order_mode, case.relation_type
    )
    implementation = (
        _run_any_order_full_task_case
        if effective_order == "any-order"
        else _run_sequential_full_task_case
    )
    return implementation(
        case,
        env=env,
        commands=commands,
        telemetry=telemetry,
        agent=agent,
        output_dir=output_dir,
        stage_max_steps=stage_max_steps,
        full_task_max_steps=full_task_max_steps,
        objective_order_mode=objective_order_mode,
        fps=fps,
        annotate_video=annotate_video,
        annotation_hold_seconds=annotation_hold_seconds,
        agent_label=agent_label,
    )


def _run_sequential_full_task_case(
    case,
    *,
    env: Any,
    commands: Any,
    telemetry: Any,
    agent: Any,
    output_dir: Path,
    stage_max_steps: int,
    full_task_max_steps: int,
    objective_order_mode: str = "relation-aware",
    fps: int,
    annotate_video: bool = False,
    annotation_hold_seconds: float = 2.0,
    agent_label: str = "Gemini R6",
) -> dict:
    case_key = f"{case.composition}::{case.case_id}"
    case_dir = output_dir / case.case_id
    video_path = case_dir / "episode.mp4"
    annotated_video_path = case_dir / "episode_annotated.mp4"
    step_trace_path = case_dir / "step_trace.jsonl"
    frames = DiskFrameBuffer(case_dir)
    step_trace: list[dict[str, Any]] = []
    instruction_schedule: list[dict[str, Any]] = []
    tracker = FullTaskObjectiveTracker(
        [
            {"name": target.name, "text": target.text, "objective": target.objective}
            for target in case.targets
        ],
        relation_type=case.relation_type,
        landmarks=case.landmarks or {},
        objective_order_mode=objective_order_mode,
    )
    error = None
    steps = 0
    success_step = None
    episode_stop_reason = None
    info: Mapping[str, Any] | None = None
    active_schedule: dict[str, Any] | None = None
    started = time.monotonic()
    try:
        commands.commands = list(case.init_commands)
        _, info = env.reset()
        info = _apply_full_task_pre_roll(case, env, info)
        frames.append(np.asarray(info["pov"]).copy())
        tracker.reset(info)
        _begin_full_task_episode(agent, case, info)
        step_trace.append(
            {
                "schema_version": 1,
                "frame_index": 0,
                "event": "initial_observation",
                "global_step": 0,
                "global_step_limit": full_task_max_steps,
                "stage_index": 1,
                "stage_count": len(case.targets),
                "stage_step": 0,
                "stage_step_limit": stage_max_steps,
                "instruction": case.targets[0].text,
                "objective_order_mode": tracker.objective_order_mode,
                "action": None,
                "objective_status": "PENDING",
                "objective_success": False,
                "newly_completed_subtasks": [],
                "transition_reason": None,
                "terminated": False,
                "truncated": False,
                "execution_error": None,
            }
        )
        for stage_index, target in enumerate(case.targets):
            if tracker.active_index != stage_index:
                raise RuntimeError(
                    "full-task tracker and instruction scheduler are out of sync"
                )
            if steps >= full_task_max_steps:
                episode_stop_reason = "global_budget_exhausted"
                break
            _begin_full_task_stage(
                agent,
                target,
                stage_index=stage_index + 1,
                stage_count=len(case.targets),
                info=info,
            )
            active_schedule = {
                "index": stage_index + 1,
                "name": target.name,
                "instruction": target.text,
                "start_step": steps + 1,
                "end_step": None,
                "stage_steps": 0,
                "objective_completed": False,
                "completion_step": None,
                "transition_reason": None,
                "objective_evidence": None,
                "completed_out_of_order": False,
                "skipped_model_calls": False,
            }
            instruction_schedule.append(active_schedule)
            transition_reason = None
            environment_stopped = False
            for _ in range(stage_max_steps):
                if steps >= full_task_max_steps:
                    transition_reason = "global_budget_exhausted"
                    break
                action = agent.forward(
                    [info["pov"]],
                    [target.text],
                    verbos=False,
                    need_crafting_table=False,
                )
                _, _, terminated, truncated, info = env.step(action)
                _observe_full_task_agent_state(agent, info)
                steps += 1
                frames.append(np.asarray(info["pov"]).copy())
                objective_completed = tracker.update(info, telemetry.last_action)
                newly_completed_subtasks = tracker.newly_completed_subtasks
                environment_stopped = bool(terminated or truncated)
                stage_step = steps - int(active_schedule["start_step"]) + 1
                step_trace.append(
                    {
                        "schema_version": 1,
                        "frame_index": len(frames) - 1,
                        "event": "step",
                        "global_step": steps,
                        "global_step_limit": full_task_max_steps,
                        "stage_index": stage_index + 1,
                        "stage_count": len(case.targets),
                        "stage_step": stage_step,
                        "stage_step_limit": stage_max_steps,
                        "instruction": target.text,
                        "objective_order_mode": tracker.objective_order_mode,
                        "action": normalize_action(telemetry.last_action),
                        "objective_status": (
                            "PASS" if objective_completed else "PENDING"
                        ),
                        "objective_success": bool(objective_completed),
                        "newly_completed_subtasks": newly_completed_subtasks,
                        "transition_reason": None,
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )
                if objective_completed:
                    transition_reason = "objective_success"
                    break
                if environment_stopped:
                    transition_reason = "environment_terminated"
                    break
            if transition_reason is None:
                if steps >= full_task_max_steps and stage_index + 1 < len(case.targets):
                    transition_reason = "global_budget_exhausted"
                else:
                    transition_reason = "stage_timeout"
            causal_prerequisite_failed = (
                case.relation_type == "causal" and transition_reason == "stage_timeout"
            )
            activate_next = (
                transition_reason in {"objective_success", "stage_timeout"}
                and (not causal_prerequisite_failed)
                and (not environment_stopped)
                and (stage_index + 1 < len(case.targets))
                and (steps < full_task_max_steps)
            )
            tracker.advance(info, reason=transition_reason, activate_next=activate_next)
            stage_evidence = tracker.evidence["subtasks"][stage_index]
            _finish_full_task_stage(
                agent,
                target,
                stage_index=stage_index + 1,
                stage_evidence=stage_evidence,
                info=info,
            )
            active_schedule.update(
                {
                    "end_step": steps,
                    "stage_steps": stage_evidence["stage_steps"],
                    "objective_completed": stage_evidence["completed"],
                    "completion_step": stage_evidence["completion_step"],
                    "transition_reason": stage_evidence["transition_reason"],
                    "objective_evidence": stage_evidence["objective_evidence"],
                    "completed_out_of_order": stage_evidence["completed_out_of_order"],
                }
            )
            if step_trace and step_trace[-1].get("global_step") == steps:
                step_trace[-1]["transition_reason"] = stage_evidence[
                    "transition_reason"
                ]
                if stage_evidence["completed"]:
                    step_trace[-1]["objective_status"] = "PASS"
                elif stage_evidence["transition_reason"] == "stage_timeout":
                    step_trace[-1]["objective_status"] = "TIMEOUT"
                elif stage_evidence["transition_reason"] == "environment_terminated":
                    step_trace[-1]["objective_status"] = "TERMINATED"
                elif stage_evidence["transition_reason"] in {
                    "execution_error",
                    "global_budget_exhausted",
                }:
                    step_trace[-1]["objective_status"] = (
                        "ERROR"
                        if stage_evidence["transition_reason"] == "execution_error"
                        else "FAIL"
                    )
            active_schedule = None
            if environment_stopped:
                episode_stop_reason = "environment_terminated"
                break
            if transition_reason == "global_budget_exhausted":
                episode_stop_reason = transition_reason
                break
            if causal_prerequisite_failed:
                episode_stop_reason = "causal_prerequisite_failed"
                break
            if stage_index + 1 == len(case.targets):
                episode_stop_reason = (
                    "all_objectives_completed"
                    if tracker.passed
                    else "all_stages_finished"
                )
                break
            if not activate_next:
                episode_stop_reason = "global_budget_exhausted"
                break
        if tracker.passed:
            success_step = max(
                (step for step in tracker.completion_steps if step is not None)
            )
        else:
            tracker.finalize(reason=episode_stop_reason or "all_stages_finished")
    except Exception as exc:
        error = _error_text(exc, agent)
        episode_stop_reason = "execution_error"
        if info is not None and tracker.active_index is not None:
            tracker.advance(info, reason="execution_error", activate_next=False)
        if active_schedule is not None:
            stage_index = int(active_schedule["index"]) - 1
            stage_evidence = tracker.evidence["subtasks"][stage_index]
            active_schedule.update(
                {
                    "end_step": steps,
                    "stage_steps": stage_evidence["stage_steps"],
                    "objective_completed": stage_evidence["completed"],
                    "completion_step": stage_evidence["completion_step"],
                    "transition_reason": "execution_error",
                    "objective_evidence": stage_evidence["objective_evidence"],
                }
            )
        tracker.finalize(reason="execution_error")
    finally:
        if step_trace and error:
            step_trace[-1]["objective_status"] = "ERROR"
            step_trace[-1]["transition_reason"] = "execution_error"
            step_trace[-1]["execution_error"] = error
        if frames:
            try:
                _save_video(frames, video_path, fps)
            except Exception as exc:
                video_path = None
                suffix = f"video save failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix
        else:
            video_path = None
        if annotate_video and frames:
            try:
                current_evidence = tracker.evidence
                write_step_trace(step_trace, step_trace_path)
                save_annotated_video(
                    frames,
                    step_trace,
                    annotated_video_path,
                    fps=fps,
                    hold_seconds=annotation_hold_seconds,
                    agent_label=agent_label,
                    relation_type=case.relation_type,
                    composition=case.composition,
                    evaluation_type="full_task",
                    final_result={
                        "execution_ok": error is None,
                        "objective_passed": tracker.passed,
                        "completed_subtasks": current_evidence.get(
                            "completed_subtasks", 0
                        ),
                        "total_subtasks": current_evidence.get(
                            "total_subtasks", len(case.targets)
                        ),
                        "stop_reason": episode_stop_reason,
                        "error": error,
                    },
                )
            except Exception as exc:
                annotated_video_path = None
                step_trace_path = None
                suffix = f"annotation save failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix
        else:
            annotated_video_path = None
            step_trace_path = None
    frames.close()
    evidence = dict(tracker.evidence)
    evidence["success_step"] = success_step
    evidence["instruction_schedule"] = instruction_schedule
    evidence["episode_stop_reason"] = episode_stop_reason
    evidence["protocol_version"] = FULL_TASK_PROTOCOL_VERSION
    return {
        "case_key": case_key,
        "evaluation_type": "full_task",
        "composition": case.composition,
        "case_id": case.case_id,
        "target_name": "full_task",
        "target_text": case.level2_text,
        "protocol_version": FULL_TASK_PROTOCOL_VERSION,
        "instruction_mode": "sequential_level1",
        "requested_objective_order_mode": tracker.requested_objective_order_mode,
        "objective_order_mode": tracker.objective_order_mode,
        "stage_max_steps": stage_max_steps,
        "full_task_max_steps": full_task_max_steps,
        "instruction_schedule": instruction_schedule,
        "episode_stop_reason": episode_stop_reason,
        "relation_type": case.relation_type,
        "subtask_count": len(case.targets),
        "base_init_command_count": len(case.base_init_commands),
        "prerequisite_command_count": 0,
        "steps": steps,
        "frame_count": len(frames),
        "objective_evidence": evidence,
        "error": error,
        "video": str(video_path.resolve()) if video_path is not None else None,
        "annotated_video": (
            str(annotated_video_path.resolve())
            if annotated_video_path is not None
            else None
        ),
        "step_trace": (
            str(step_trace_path.resolve()) if step_trace_path is not None else None
        ),
        "video_annotation": {
            "enabled": bool(annotate_video),
            "layout": "in_frame_overlay",
            "hold_seconds": float(annotation_hold_seconds),
            "trace_schema_version": 1,
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "finished_at": datetime.now().astimezone().isoformat(),
    }


def _bgr(pov: Any) -> np.ndarray:
    value = np.asarray(pov, dtype=np.uint8)
    return cv2.cvtColor(value, cv2.COLOR_RGB2BGR)


def _scene_signature(info: Mapping[str, Any]) -> dict[str, Any]:
    inventory = info.get("inventory") or {}
    inventory_rows = []
    if isinstance(inventory, Mapping):
        for slot, item in inventory.items():
            if isinstance(item, Mapping) and str(item.get("type", "air")) not in {
                "",
                "air",
                "minecraft:air",
            }:
                inventory_rows.append(
                    (
                        str(slot),
                        str(item.get("type")),
                        int(float(item.get("quantity", 0))),
                    )
                )
    blocks = []
    for voxel in info.get("voxels") or []:
        if not isinstance(voxel, Mapping):
            continue
        block_type = str(voxel.get("type", "air")).removeprefix("minecraft:")
        if block_type == "air":
            continue
        relative = tuple((round(float(voxel[axis])) for axis in ("x", "y", "z")))
        if not (
            -8 <= relative[0] <= 8
            and -2 <= relative[1] <= 6
            and (-10 <= relative[2] <= 8)
        ):
            continue
        blocks.append(relative + (block_type,))
    return {"inventory": sorted(inventory_rows), "blocks": sorted(blocks)}


def _hotbar_snapshot(info: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return all nine user-facing hotbar slots, including empty slots."""
    inventory = info.get("inventory") or {}
    if not isinstance(inventory, Mapping):
        inventory = {}
    rows = []
    for index in range(9):
        item = inventory.get(str(index), inventory.get(index, {}))
        if not isinstance(item, Mapping):
            item = {}
        item_type = str(item.get("type") or "").removeprefix("minecraft:")
        if item_type in {"", "air", "none"}:
            item_type = None
        quantity = int(float(item.get("quantity", 0))) if item_type else 0
        rows.append({"slot": index + 1, "item": item_type, "quantity": quantity})
    return rows


_SETTLE_TICKS = 20
_SETTLE_SECONDS = 6.5


def _settle(env) -> Mapping[str, Any]:
    """Idle until the toasts have expired; return the info of the last tick."""
    deadline = time.monotonic() + _SETTLE_SECONDS
    info: Mapping[str, Any] = {}
    ticks = 0
    while ticks < _SETTLE_TICKS or time.monotonic() < deadline:
        _, _, _, _, info = env.step(env.noop_action())
        ticks += 1
    return info


def _validate_scene(
    composition, cases, env, commands, telemetry, output_dir: Path
) -> dict:
    commands.commands = list(composition.init_commands)
    if cases and cases[0].target.objective is not None:
        _, warmup_info = env.reset()
        _apply_case_pre_roll(cases[0], env, warmup_info)
        _settle(env)
    reset_frames: list[np.ndarray] = []
    signatures: list[dict[str, Any]] = []
    positions: list[tuple[float, float, float]] = []
    vital_signs: list[dict[str, float]] = []
    assertion_evidence = None
    base_info: Mapping[str, Any] | None = None
    last_reset_info: Mapping[str, Any] | None = None
    last_stable_info: Mapping[str, Any] | None = None
    for reset_index in range(2):
        _, reset_info = env.reset()
        reset_info = _apply_case_pre_roll(cases[0], env, reset_info)
        origin = np.asarray(player_position(reset_info), dtype=np.float64)
        info = _settle(env)
        last_reset_info = reset_info
        last_stable_info = info
        if base_info is None:
            base_info = info
        reset_frames.append(_bgr(info["pov"]))
        signatures.append(_scene_signature(info))
        local_position = np.asarray(player_position(info), dtype=np.float64) - origin
        positions.append(tuple((float(value) for value in local_position)))
        vital_signs.append(
            {
                "health": float(np.asarray(info.get("health", 0)).reshape(-1)[0]),
                "food_level": float(
                    np.asarray(info.get("food_level", 0)).reshape(-1)[0]
                ),
            }
        )
        tracker = ObjectiveTracker(
            composition.scene_assertion, landmarks=composition.landmarks or {}
        )
        tracker.reset(reset_info)
        tracker.update(info, telemetry.last_action)
        assertion_evidence = tracker.evidence
        if not tracker.passed:
            failure_frame = output_dir / "scene_assertion_failure.png"
            cv2.imwrite(str(failure_frame), _bgr(info["pov"]))
            observed_counts: dict[str, int] = {}
            for block in _scene_signature(info)["blocks"]:
                observed_counts[block[-1]] = observed_counts.get(block[-1], 0) + 1
            raise RuntimeError(
                f"Scene assertion failed on reset {reset_index + 1}: observed_block_counts={observed_counts}; {tracker.evidence}"
            )
    cv2.imwrite(str(output_dir / "scene_reset.png"), reset_frames[0])
    cv2.imwrite(str(output_dir / "scene_reset_second.png"), reset_frames[1])
    comparison_mode = _write_reset_comparison(
        reset_frames[0], reset_frames[1], output_dir / "scene_reset_comparison.png"
    )
    pixel_difference = float(
        np.mean(
            np.abs(reset_frames[0].astype(np.int16) - reset_frames[1].astype(np.int16))
        )
    )

    def block_counts(signature: Mapping[str, Any]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in signature["blocks"]:
            counts[row[-1]] = counts.get(row[-1], 0) + 1
        return counts

    inventory_stable = signatures[0]["inventory"] == signatures[1]["inventory"]
    observed_block_counts = [block_counts(signature) for signature in signatures]
    block_counts_stable = observed_block_counts[0] == observed_block_counts[1]
    stable_structure_and_inventory = inventory_stable and block_counts_stable
    stable_position = bool(np.allclose(positions[0], positions[1], atol=0.05, rtol=0.0))
    full_vitals = all(
        (
            values["health"] >= 19.9 and values["food_level"] >= 19.9
            for values in vital_signs
        )
    )
    stable_state = stable_structure_and_inventory and stable_position and full_vitals
    stable_frame = pixel_difference <= 12.0
    reset_diagnostics = {
        "stable_structure_and_inventory": stable_structure_and_inventory,
        "inventory_stable": inventory_stable,
        "inventories": [signature["inventory"] for signature in signatures],
        "block_counts_stable": block_counts_stable,
        "block_counts": observed_block_counts,
        "stable_position": stable_position,
        "full_vitals": full_vitals,
        "positions": positions,
        "vital_signs": vital_signs,
        "pixel_mean_abs_diff": pixel_difference,
    }
    (output_dir / "scene_reset_diagnostics.json").write_text(
        json.dumps(reset_diagnostics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not stable_state or not stable_frame:
        raise RuntimeError(
            f"Scene reset is not deterministic: stable_state={stable_state}, pixel_mean_abs_diff={pixel_difference:.3f}; {reset_diagnostics}"
        )
    negatives = []
    first_case = cases[0]
    first_tracker = ObjectiveTracker(
        first_case.target.objective, landmarks=first_case.landmarks or {}
    )
    first_tracker.reset(last_reset_info or {})
    first_passed = first_tracker.update(last_stable_info or {}, telemetry.last_action)
    negatives.append(
        {
            "case_id": first_case.case_id,
            "passed": first_passed,
            "evidence": first_tracker.evidence,
            "hotbar": _hotbar_snapshot(last_stable_info or {}),
            "mainhand": equipped_item(last_stable_info or {}) or None,
        }
    )
    if first_passed:
        raise RuntimeError(f"No-op incorrectly passed {first_case.case_id}")
    for case in cases[1:]:
        commands.commands = list(case.init_commands)
        _, reset_info = env.reset()
        reset_info = _apply_case_pre_roll(case, env, reset_info)
        tracker = ObjectiveTracker(
            case.target.objective, landmarks=case.landmarks or {}
        )
        tracker.reset(reset_info)
        _, _, _, _, info = env.step(env.noop_action())
        passed = tracker.update(info, telemetry.last_action)
        negatives.append(
            {
                "case_id": case.case_id,
                "passed": passed,
                "evidence": tracker.evidence,
                "hotbar": _hotbar_snapshot(info),
                "mainhand": equipped_item(info) or None,
            }
        )
        if passed:
            raise RuntimeError(f"No-op incorrectly passed {case.case_id}")
    inventory_targets: set[str] = set()

    def collect_inventory_targets(spec: Mapping[str, Any] | None) -> None:
        if not isinstance(spec, Mapping):
            return
        if spec.get("kind") in {
            "inventory_count",
            "inventory_delta",
            "equipped_item",
        } and spec.get("target"):
            inventory_targets.add(str(spec["target"]).removeprefix("minecraft:"))
        for child in spec.get("conditions", []):
            collect_inventory_targets(child)

    collect_inventory_targets(composition.scene_assertion)
    for case in cases:
        collect_inventory_targets(case.target.objective)
    payload = {
        "schema_version": 1,
        "composition": composition.name,
        "comparison_mode": comparison_mode,
        "reset_assertion": assertion_evidence,
        "stable_state": stable_state,
        "reset_diagnostics": reset_diagnostics,
        "pixel_mean_abs_diff": pixel_difference,
        "stable_frame": stable_frame,
        "noop_negative_cases": negatives,
        "inventory": {
            target: inventory_count(base_info or {}, target)
            for target in sorted(inventory_targets)
        },
    }
    path = output_dir / "scene_validation.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _full_task_objective_order_matches(
    rollout: Mapping[str, Any] | None, expected: str
) -> bool:
    """Treat unlabelled legacy full-task results as sequential rollouts."""
    if not isinstance(rollout, Mapping):
        return False
    evidence = rollout.get("objective_evidence") or {}
    recorded = rollout.get("objective_order_mode")
    if not recorded and isinstance(evidence, Mapping):
        recorded = evidence.get("objective_order_mode")
    if str(recorded or "sequential") != expected:
        return False
    instruction_mode = rollout.get("instruction_mode")
    if not instruction_mode and isinstance(evidence, Mapping):
        instruction_mode = evidence.get("instruction_mode")
    if expected == "any-order":
        protocol_version = rollout.get("protocol_version")
        if not protocol_version and isinstance(evidence, Mapping):
            protocol_version = evidence.get("protocol_version")
        try:
            protocol_is_current = (
                int(protocol_version or 0) >= FULL_TASK_PROTOCOL_VERSION
            )
        except (TypeError, ValueError):
            protocol_is_current = False
        return instruction_mode == "unordered_level1_set" and protocol_is_current
    return instruction_mode in {None, "sequential_level1"}


def _rollout_artifacts_complete(
    rollout: Mapping[str, Any] | None, annotate_video: bool
) -> bool:
    if not rollout:
        return False
    video = rollout.get("video")
    if not isinstance(video, str) or not Path(video).is_file():
        return False
    if not annotate_video:
        return True
    annotated = rollout.get("annotated_video")
    trace = rollout.get("step_trace")
    return (
        isinstance(annotated, str)
        and Path(annotated).is_file()
        and isinstance(trace, str)
        and Path(trace).is_file()
    )


def _full_task_execution_completed(
    rollout: Mapping[str, Any] | None,
    *,
    annotation_required: bool,
    evidence_required: bool,
) -> bool:
    if not rollout or rollout.get("error") is not None:
        return False
    if evidence_required and (not isinstance(rollout.get("objective_evidence"), dict)):
        return False
    return _rollout_artifacts_complete(rollout, annotation_required)


def _error_text(exc: Exception, agent: Any) -> str:
    text = f"{type(exc).__name__}: {exc}"
    secret = getattr(agent, "api_key", None)
    return (
        text.replace(secret, "[redacted]")
        if isinstance(secret, str) and secret
        else text
    )


def _write_reset_comparison(
    first: np.ndarray, second: np.ndarray, output_path: Path
) -> str:
    canvas = np.hstack([first, second])
    shade = canvas.copy()
    cv2.rectangle(shade, (0, 0), (canvas.shape[1], 42), (12, 14, 18), -1)
    canvas = cv2.addWeighted(shade, 0.78, canvas, 0.22, 0)
    for label, x in [
        ("deterministic reset #1", 18),
        ("deterministic reset #2", first.shape[1] + 18),
    ]:
        cv2.putText(
            canvas,
            label,
            (x, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Could not write {output_path}")
    return "deterministic_resets"

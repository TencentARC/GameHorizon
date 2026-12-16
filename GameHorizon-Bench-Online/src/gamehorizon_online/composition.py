"""Explicit task configurations and isolated/continuous episode definitions."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Sequence, Tuple


class CompositionConfigError(ValueError):
    """Raised when a compositional task cannot produce reliable test cases."""


@dataclass(frozen=True)
class AtomicTask:
    name: str
    text: str
    criteria_path: Path | None
    success_state_commands: Tuple[str, ...]
    objective: Mapping[str, Any] | None = None
    pre_roll_actions: Tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class Composition:
    name: str
    config_path: Path
    init_commands: Tuple[str, ...]
    subtasks: Tuple[AtomicTask, ...]
    operators: Tuple[str, ...]
    level2_text: str | None = None
    relation_type: str | None = None
    source: Mapping[str, Any] | None = None
    landmarks: Mapping[str, Mapping[str, Sequence[float]]] | None = None
    scene_assertion: Mapping[str, Any] | None = None
    pre_roll_camera: Tuple[float, float] | None = None


@dataclass(frozen=True)
class SubtaskTestCase:
    composition: str
    index: int
    target: AtomicTask
    prerequisites: Tuple[str, ...]
    base_init_commands: Tuple[str, ...]
    prerequisite_success_commands: Tuple[str, ...]
    previous_operator: str | None
    level2_text: str | None = None
    relation_type: str | None = None
    source: Mapping[str, Any] | None = None
    landmarks: Mapping[str, Mapping[str, Sequence[float]]] | None = None
    pre_roll_camera: Tuple[float, float] | None = None
    pre_roll_actions: Tuple[Mapping[str, Any], ...] = ()

    @property
    def case_id(self) -> str:
        return f"subtask_{self.index:02d}_{self.target.name}"

    @property
    def init_commands(self) -> Tuple[str, ...]:
        return self.base_init_commands + self.prerequisite_success_commands

    def as_dict(self, output_path: Path | None = None) -> dict:
        result = {
            "case_id": self.case_id,
            "subtask_index": self.index,
            "target_name": self.target.name,
            "target_text": self.target.text,
            "previous_operator": self.previous_operator,
            "prerequisites_assumed_successful": list(self.prerequisites),
            "base_init_commands": list(self.base_init_commands),
            "prerequisite_success_commands": list(self.prerequisite_success_commands),
            "init_commands": list(self.init_commands),
            "target_success_state_commands": list(self.target.success_state_commands),
            "criteria_path": (
                str(self.target.criteria_path.resolve())
                if self.target.criteria_path is not None
                else None
            ),
            "objective": self.target.objective,
            "level2_text": self.level2_text,
            "relation_type": self.relation_type,
            "source": self.source,
            "landmarks": self.landmarks,
            "pre_roll_camera": (
                list(self.pre_roll_camera) if self.pre_roll_camera else None
            ),
            "pre_roll_actions": [dict(action) for action in self.pre_roll_actions],
        }
        if output_path is not None:
            result["output_path"] = str(output_path.resolve())
        return result


@dataclass(frozen=True)
class FullTaskTestCase:
    """One continuous episode that must complete an entire composition."""

    composition: str
    targets: Tuple[AtomicTask, ...]
    base_init_commands: Tuple[str, ...]
    level2_text: str
    relation_type: str
    source: Mapping[str, Any] | None = None
    landmarks: Mapping[str, Mapping[str, Sequence[float]]] | None = None
    pre_roll_camera: Tuple[float, float] | None = None

    @property
    def case_id(self) -> str:
        return "full_task"

    @property
    def init_commands(self) -> Tuple[str, ...]:
        return self.base_init_commands

    @property
    def instructions(self) -> Tuple[str, ...]:
        """Configured Level-1 prompts used by the selected rollout policy."""
        return tuple((target.text for target in self.targets))

    def as_dict(self, output_path: Path | None = None) -> dict:
        result = {
            "case_id": self.case_id,
            "evaluation_type": "full_task",
            "target_text": self.level2_text,
            "instruction_mode": "sequential_level1",
            "level1_instructions": list(self.instructions),
            "level2_text": self.level2_text,
            "relation_type": self.relation_type,
            "base_init_commands": list(self.base_init_commands),
            "init_commands": list(self.init_commands),
            "source": self.source,
            "landmarks": self.landmarks,
            "pre_roll_camera": (
                list(self.pre_roll_camera) if self.pre_roll_camera else None
            ),
            "subtasks": [
                {
                    "index": index,
                    "name": target.name,
                    "text": target.text,
                    "objective": target.objective,
                }
                for index, target in enumerate(self.targets, 1)
            ],
        }
        if output_path is not None:
            result["output_path"] = str(output_path.resolve())
        return result


def _validate_commands(value: object, source: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        (isinstance(command, str) and command.startswith("/") for command in value)
    ):
        raise CompositionConfigError(
            f"{source} must be a list of Minecraft commands beginning with '/'"
        )
    return tuple(value)


def _validate_pre_roll_actions(
    value: object, source: str
) -> Tuple[Mapping[str, Any], ...]:
    """Validate agent actions applied after reset but before scoring starts."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise CompositionConfigError(f"{source} must be a list of action mappings")
    actions: list[Mapping[str, Any]] = []
    for index, action in enumerate(value):
        if not isinstance(action, dict) or not action:
            raise CompositionConfigError(
                f"{source}[{index}] must be a non-empty action mapping"
            )
        for name, action_value in action.items():
            if not isinstance(name, str) or not name:
                raise CompositionConfigError(
                    f"{source}[{index}] action names must be non-empty strings"
                )
            if isinstance(action_value, bool):
                continue
            if isinstance(action_value, (int, float)):
                continue
            if (
                isinstance(action_value, list)
                and action_value
                and all(
                    (
                        isinstance(item, (int, float)) and (not isinstance(item, bool))
                        for item in action_value
                    )
                )
            ):
                continue
            raise CompositionConfigError(
                f"{source}[{index}].{name} must be a number or non-empty number list"
            )
        actions.append(dict(action))
    return tuple(actions)


def _load_explicit_composition(
    config_path: Path, data: Mapping[str, Any]
) -> Composition:
    """Load a schema-v2 composition with explicit subtasks and scene metadata."""
    name = data.get("name", config_path.stem)
    level2_text = data.get("level2_text")
    relation_type = data.get("relation_type")
    subtasks_data = data.get("subtasks")
    scene = data.get("scene") or {}
    if not isinstance(name, str) or not name.strip():
        raise CompositionConfigError(
            f"Explicit composition in {config_path} has no name"
        )
    if not isinstance(level2_text, str) or not level2_text.strip():
        raise CompositionConfigError(
            f"Explicit composition {name!r} has no non-empty level2_text"
        )
    if relation_type not in {"causal", "thematic"}:
        raise CompositionConfigError(
            f"Explicit composition {name!r} must use causal or thematic relation_type"
        )
    if not isinstance(subtasks_data, list) or not subtasks_data:
        raise CompositionConfigError(
            f"Explicit composition {name!r} must contain a non-empty subtasks list"
        )
    if not isinstance(scene, dict):
        raise CompositionConfigError(f"scene in {config_path} must be a mapping")
    subtasks: List[AtomicTask] = []
    seen_names: set[str] = set()
    for position, task_data in enumerate(subtasks_data, 1):
        if not isinstance(task_data, dict):
            raise CompositionConfigError(
                f"subtasks[{position}] in {config_path} must be a mapping"
            )
        task_name = task_data.get("name")
        task_text = task_data.get("text")
        objective = task_data.get("objective")
        if not isinstance(task_name, str) or not task_name.strip():
            raise CompositionConfigError(f"subtasks[{position}] has no name")
        if task_name in seen_names:
            raise CompositionConfigError(f"Duplicate explicit subtask {task_name!r}")
        if not isinstance(task_text, str) or not task_text.strip():
            raise CompositionConfigError(f"subtask {task_name!r} has no text")
        if not isinstance(objective, dict) or not objective:
            raise CompositionConfigError(
                f"subtask {task_name!r} requires an objective mapping"
            )
        success_commands = _validate_commands(
            task_data.get("success_state_commands"),
            f"success_state_commands for {task_name}",
        )
        if not success_commands:
            raise CompositionConfigError(
                f"subtask {task_name!r} requires a canonical success state"
            )
        seen_names.add(task_name)
        subtasks.append(
            AtomicTask(
                name=task_name,
                text=task_text.strip(),
                criteria_path=None,
                success_state_commands=success_commands,
                objective=objective,
                pre_roll_actions=_validate_pre_roll_actions(
                    task_data.get("pre_roll_actions"),
                    f"pre_roll_actions for {task_name}",
                ),
            )
        )
    landmarks = scene.get("landmarks") or {}
    if not isinstance(landmarks, dict):
        raise CompositionConfigError("scene.landmarks must be a mapping")
    for landmark_name, bounds in landmarks.items():
        if not isinstance(landmark_name, str) or not isinstance(bounds, dict):
            raise CompositionConfigError("Every landmark must be a named mapping")
        if set(bounds) != {"min", "max"}:
            raise CompositionConfigError(
                f"Landmark {landmark_name!r} must contain exactly min and max"
            )
        for key in ("min", "max"):
            value = bounds[key]
            if (
                not isinstance(value, list)
                or len(value) != 3
                or (not all((isinstance(item, (int, float)) for item in value)))
            ):
                raise CompositionConfigError(
                    f"Landmark {landmark_name!r}.{key} must contain three numbers"
                )
    source = data.get("source") or {}
    if not isinstance(source, dict):
        raise CompositionConfigError("source must be a mapping")
    scene_assertion = scene.get("assertion")
    if scene_assertion is not None and (not isinstance(scene_assertion, dict)):
        raise CompositionConfigError("scene.assertion must be a mapping")
    pre_roll_camera_data = scene.get("pre_roll_camera")
    pre_roll_camera = None
    if pre_roll_camera_data is not None:
        if (
            not isinstance(pre_roll_camera_data, list)
            or len(pre_roll_camera_data) != 2
            or (
                not all(
                    (isinstance(value, (int, float)) for value in pre_roll_camera_data)
                )
            )
        ):
            raise CompositionConfigError(
                "scene.pre_roll_camera must contain pitch and yaw deltas"
            )
        pre_roll_camera = (
            float(pre_roll_camera_data[0]),
            float(pre_roll_camera_data[1]),
        )
    return Composition(
        name=name.strip(),
        config_path=config_path,
        init_commands=_validate_commands(
            data.get("custom_init_commands", []),
            f"custom_init_commands in {config_path}",
        ),
        subtasks=tuple(subtasks),
        operators=tuple(("and" for _ in range(len(subtasks) - 1))),
        level2_text=level2_text.strip(),
        relation_type=relation_type,
        source=source,
        landmarks=landmarks,
        scene_assertion=scene_assertion,
        pre_roll_camera=pre_roll_camera,
    )


def build_subtask_cases(
    composition: Composition, *, start_at: int = 1, only: int | None = None
) -> Tuple[SubtaskTestCase, ...]:
    """Return independent cases, optionally starting at/targeting a subtask."""
    count = len(composition.subtasks)
    if start_at < 1 or start_at > count:
        raise CompositionConfigError(
            f"start_at must be between 1 and {count}, got {start_at}"
        )
    if only is not None and (only < 1 or only > count):
        raise CompositionConfigError(f"only must be between 1 and {count}, got {only}")
    indexes: Sequence[int]
    if only is not None:
        indexes = (only - 1,)
    else:
        indexes = range(start_at - 1, count)
    cases: List[SubtaskTestCase] = []
    for target_index in indexes:
        prior = composition.subtasks[:target_index]
        checkpoint_commands = tuple(
            (command for subtask in prior for command in subtask.success_state_commands)
        )
        cases.append(
            SubtaskTestCase(
                composition=composition.name,
                index=target_index + 1,
                target=composition.subtasks[target_index],
                prerequisites=tuple((subtask.name for subtask in prior)),
                base_init_commands=composition.init_commands,
                prerequisite_success_commands=checkpoint_commands,
                previous_operator=(
                    composition.operators[target_index - 1]
                    if target_index > 0
                    else None
                ),
                level2_text=composition.level2_text,
                relation_type=composition.relation_type,
                source=composition.source,
                landmarks=composition.landmarks,
                pre_roll_camera=composition.pre_roll_camera,
                pre_roll_actions=composition.subtasks[target_index].pre_roll_actions,
            )
        )
    return tuple(cases)


def build_full_task_case(composition: Composition) -> FullTaskTestCase:
    """Build the continuous full-task episode for an explicit ins-plan task."""
    if composition.relation_type not in {"causal", "thematic"}:
        raise CompositionConfigError(
            f"Composition {composition.name!r} has no causal/thematic relation_type"
        )
    if not composition.level2_text:
        raise CompositionConfigError(
            f"Composition {composition.name!r} has no Level-2 instruction"
        )
    missing = [target.name for target in composition.subtasks if not target.objective]
    if missing:
        raise CompositionConfigError(
            f"Composition {composition.name!r} cannot run a full-task objective; missing objective(s): {', '.join(missing)}"
        )
    return FullTaskTestCase(
        composition=composition.name,
        targets=composition.subtasks,
        base_init_commands=composition.init_commands,
        level2_text=composition.level2_text,
        relation_type=composition.relation_type,
        source=composition.source,
        landmarks=composition.landmarks,
        pre_roll_camera=composition.pre_roll_camera,
    )

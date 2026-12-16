"""Deterministic objective predicates for MCU rollout trajectories."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

try:
    import numpy as np
except ModuleNotFoundError:  # Unit tests do not require NumPy.
    np = None


class ObjectiveSpecError(ValueError):
    """Raised when an objective cannot be evaluated deterministically."""


def _number(value: Any) -> float:
    if np is not None and isinstance(value, np.ndarray):
        return float(value.reshape(-1)[0]) if value.size else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _plain_name(value: Any) -> str:
    return str(value or "").removeprefix("minecraft:")


def inventory_count(info: Mapping[str, Any], target: str) -> int:
    inventory = info.get("inventory") or {}
    if not isinstance(inventory, Mapping):
        return 0
    target = _plain_name(target)
    total = 0
    for item in inventory.values():
        if not isinstance(item, Mapping):
            continue
        if _plain_name(item.get("type")) == target:
            total += int(_number(item.get("quantity", 0)))
    return total


def equipped_item(info: Mapping[str, Any], slot: str = "mainhand") -> str:
    """Return the plain Minecraft item name equipped in the requested slot."""

    equipped = info.get("equipped_items") or {}
    if isinstance(equipped, Mapping):
        value = equipped.get(slot, {})
    else:
        value = {}
    if isinstance(value, Mapping):
        return _plain_name(value.get("type"))
    return _plain_name(value)


def event_count(info: Mapping[str, Any], event: str, target: str) -> float:
    values = info.get(event) or {}
    if not isinstance(values, Mapping):
        return 0.0
    target = _plain_name(target)
    return max(
        (_number(values.get(key, 0)) for key in (target, f"minecraft:{target}")),
        default=0.0,
    )


def player_position(info: Mapping[str, Any]) -> tuple[float, float, float]:
    value = info.get("player_pos") or info.get("location_stats") or {}
    if not isinstance(value, Mapping):
        return (0.0, 0.0, 0.0)
    return (_number(value.get("x")), _number(value.get("y")), _number(value.get("z")))


def _action_active(action: Mapping[str, Any] | None, name: str) -> bool:
    if not isinstance(action, Mapping):
        return False
    value = action.get(name, 0)
    if np is not None and isinstance(value, np.ndarray):
        return bool(value.size and value.reshape(-1)[0])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return bool(value and value[0])
    return bool(value)


class ObjectiveTracker:
    """Evaluate a declarative objective against a complete rollout trajectory.

    Landmark bounds are relative to the reset position. Event and inventory
    predicates use reset values as their baselines. Predicates such as GUI
    interaction and voxel placement remember whether they were ever satisfied.
    """

    def __init__(
        self,
        spec: Mapping[str, Any],
        *,
        landmarks: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    ) -> None:
        if not isinstance(spec, Mapping) or not spec:
            raise ObjectiveSpecError("objective spec must be a non-empty mapping")
        self.spec = deepcopy(dict(spec))
        self.landmarks = dict(landmarks or {})
        self.baseline: dict[str, Any] = {}
        self.origin = (0.0, 0.0, 0.0)
        self.steps = 0
        self.action_counts: dict[str, int] = {}
        self.ever: dict[str, bool] = {}
        self.sequence_progress: dict[str, int] = {}
        self.matched_event_counts: dict[str, float] = {}
        self.last_event_counts: dict[str, float] = {}
        self.last_info: Mapping[str, Any] = {}
        self._validate(self.spec, "root")

    def _validate(self, spec: Mapping[str, Any], path: str) -> None:
        kind = spec.get("kind")
        supported = {
            "all",
            "any",
            "event_delta",
            "event_delta_while_equipped",
            "inventory_delta",
            "inventory_count",
            "equipped_item",
            "gui_in_zone",
            "voxel_count",
            "visit_sequence",
            "action_count",
            "pitch",
        }
        if kind not in supported:
            raise ObjectiveSpecError(f"unsupported objective kind at {path}: {kind!r}")
        if kind in {"all", "any"}:
            conditions = spec.get("conditions")
            if not isinstance(conditions, list) or not conditions:
                raise ObjectiveSpecError(f"{path}.conditions must be a non-empty list")
            for index, child in enumerate(conditions):
                if not isinstance(child, Mapping):
                    raise ObjectiveSpecError(
                        f"{path}.conditions[{index}] must be a mapping"
                    )
                self._validate(child, f"{path}.{index}")
        if kind in {"gui_in_zone", "voxel_count"}:
            self._bounds(str(spec.get("landmark", "")))
        if kind == "equipped_item" and not _plain_name(spec.get("target")):
            raise ObjectiveSpecError(f"{path}.target must be a non-empty item name")
        if kind == "event_delta_while_equipped":
            if not str(spec.get("event", "")).strip():
                raise ObjectiveSpecError(f"{path}.event must be a non-empty event name")
            if not _plain_name(spec.get("target")):
                raise ObjectiveSpecError(
                    f"{path}.target must be a non-empty event target"
                )
            if not _plain_name(spec.get("equipped_item")):
                raise ObjectiveSpecError(
                    f"{path}.equipped_item must be a non-empty item name"
                )
        if kind == "inventory_delta" and not isinstance(spec.get("latch", False), bool):
            raise ObjectiveSpecError(f"{path}.latch must be a boolean")
        if kind == "visit_sequence":
            zones = spec.get("landmarks")
            if not isinstance(zones, list) or not zones:
                raise ObjectiveSpecError(f"{path}.landmarks must be a non-empty list")
            for zone in zones:
                self._bounds(str(zone))

    def reset(self, info: Mapping[str, Any]) -> None:
        self.origin = player_position(info)
        self.steps = 0
        self.action_counts.clear()
        self.ever.clear()
        self.sequence_progress.clear()
        self.matched_event_counts.clear()
        self.last_event_counts.clear()
        self.last_info = info
        self.baseline = {
            "inventory": {
                target: inventory_count(info, target)
                for target in self._targets(self.spec, "inventory_delta")
            },
            "events": {
                (event, target): event_count(info, event, target)
                for event, target in self._event_targets(self.spec)
            },
        }
        self._observe(self.spec, info, None, "root")

    def update(
        self,
        info: Mapping[str, Any],
        action: Mapping[str, Any] | None = None,
    ) -> bool:
        self.steps += 1
        self.last_info = info
        for action_name in self._action_names(self.spec):
            if _action_active(action, action_name):
                self.action_counts[action_name] = (
                    self.action_counts.get(action_name, 0) + 1
                )
        self._observe(self.spec, info, action, "root")
        return self.passed

    @property
    def passed(self) -> bool:
        return self._evaluate(self.spec, self.last_info, "root")

    @property
    def evidence(self) -> dict[str, Any]:
        leaves: list[dict[str, Any]] = []
        self._collect_evidence(self.spec, self.last_info, "root", leaves)
        return {
            "spec": self.spec,
            "success": self.passed,
            "steps_observed": self.steps,
            "origin": list(self.origin),
            "action_counts": dict(self.action_counts),
            "leaves": leaves,
        }

    def _targets(self, spec: Mapping[str, Any], kind: str) -> set[str]:
        result: set[str] = set()
        if spec.get("kind") == kind:
            result.add(str(spec["target"]))
        for child in spec.get("conditions", []):
            result.update(self._targets(child, kind))
        return result

    def _event_targets(self, spec: Mapping[str, Any]) -> set[tuple[str, str]]:
        result: set[tuple[str, str]] = set()
        if spec.get("kind") in {"event_delta", "event_delta_while_equipped"}:
            result.add((str(spec["event"]), str(spec["target"])))
        for child in spec.get("conditions", []):
            result.update(self._event_targets(child))
        return result

    def _action_names(self, spec: Mapping[str, Any]) -> set[str]:
        result: set[str] = set()
        if spec.get("kind") == "action_count":
            result.add(str(spec["action"]))
        for child in spec.get("conditions", []):
            result.update(self._action_names(child))
        return result

    def _bounds(self, name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
        bounds = self.landmarks.get(name)
        if not isinstance(bounds, Mapping):
            raise ObjectiveSpecError(f"unknown landmark {name!r}")
        minimum, maximum = bounds.get("min"), bounds.get("max")
        if not isinstance(minimum, Sequence) or not isinstance(maximum, Sequence):
            raise ObjectiveSpecError(f"landmark {name!r} must define min/max")
        if len(minimum) != 3 or len(maximum) != 3:
            raise ObjectiveSpecError(
                f"landmark {name!r} bounds must be three-dimensional"
            )
        return tuple(map(float, minimum)), tuple(map(float, maximum))

    def _relative(self, position: Sequence[float]) -> tuple[float, float, float]:
        return tuple(float(position[index]) - self.origin[index] for index in range(3))

    def _in_zone(self, position: Sequence[float], name: str) -> bool:
        relative = self._relative(position)
        return self._in_relative_zone(relative, name)

    def _in_relative_zone(self, position: Sequence[float], name: str) -> bool:
        minimum, maximum = self._bounds(name)
        return all(
            minimum[index] <= float(position[index]) <= maximum[index]
            for index in range(3)
        )

    def _voxel_count(self, info: Mapping[str, Any], spec: Mapping[str, Any]) -> int:
        target = _plain_name(spec.get("target"))
        landmark = str(spec["landmark"])
        count = 0
        voxels = info.get("voxels") or []
        if not isinstance(voxels, Sequence):
            return 0
        player_offset = self._relative(player_position(info))
        for voxel in voxels:
            if (
                not isinstance(voxel, Mapping)
                or _plain_name(voxel.get("type")) != target
            ):
                continue
            # MineStudio's VoxelAction reports coordinates relative to the
            # current player. Translate them back into the reset-origin frame
            # used by configured landmarks before testing the zone.
            position = tuple(
                _number(voxel.get(axis)) + player_offset[index]
                for index, axis in enumerate(("x", "y", "z"))
            )
            if self._in_relative_zone(position, landmark):
                count += 1
        return count

    def _observe(
        self,
        spec: Mapping[str, Any],
        info: Mapping[str, Any],
        action: Mapping[str, Any] | None,
        path: str,
    ) -> None:
        kind = spec["kind"]
        if kind in {"all", "any"}:
            for index, child in enumerate(spec["conditions"]):
                self._observe(child, info, action, f"{path}.{index}")
            return
        if kind == "gui_in_zone":
            gui_open = bool(info.get("is_gui_open", info.get("isGuiOpen", False)))
            if gui_open and self._in_zone(player_position(info), str(spec["landmark"])):
                self.ever[path] = True
        elif kind == "equipped_item":
            slot = str(spec.get("slot", "mainhand"))
            if equipped_item(info, slot) == _plain_name(spec.get("target")):
                self.ever[path] = True
        elif kind == "inventory_delta" and spec.get("latch", False):
            target = str(spec["target"])
            delta = inventory_count(info, target) - self.baseline.get(
                "inventory", {}
            ).get(target, 0)
            if delta >= int(spec.get("minimum", 1)):
                self.ever[path] = True
        elif kind == "event_delta_while_equipped":
            event = str(spec["event"])
            target = str(spec["target"])
            current = event_count(info, event, target)
            previous = self.last_event_counts.setdefault(path, current)
            delta = max(0.0, current - previous)
            slot = str(spec.get("slot", "mainhand"))
            required_item = _plain_name(spec.get("equipped_item"))
            if (
                self.steps > 0
                and delta > 0
                and equipped_item(info, slot) == required_item
            ):
                self.matched_event_counts[path] = (
                    self.matched_event_counts.get(path, 0.0) + delta
                )
            self.last_event_counts[path] = current
        elif kind == "voxel_count":
            if spec.get("maximum") is None and self._voxel_count(info, spec) >= int(
                spec.get("minimum", 1)
            ):
                self.ever[path] = True
        elif kind == "visit_sequence":
            zones = [str(value) for value in spec["landmarks"]]
            progress = self.sequence_progress.get(path, 0)
            position = player_position(info)
            while progress < len(zones) and self._in_zone(position, zones[progress]):
                progress += 1
            self.sequence_progress[path] = progress

    def _evaluate(
        self, spec: Mapping[str, Any], info: Mapping[str, Any], path: str
    ) -> bool:
        kind = spec["kind"]
        if kind == "all":
            return all(
                self._evaluate(child, info, f"{path}.{index}")
                for index, child in enumerate(spec["conditions"])
            )
        if kind == "any":
            return any(
                self._evaluate(child, info, f"{path}.{index}")
                for index, child in enumerate(spec["conditions"])
            )
        if kind == "event_delta":
            key = (str(spec["event"]), str(spec["target"]))
            delta = event_count(info, *key) - self.baseline.get("events", {}).get(
                key, 0.0
            )
            return delta >= float(spec.get("minimum", 1))
        if kind == "event_delta_while_equipped":
            return self.matched_event_counts.get(path, 0.0) >= float(
                spec.get("minimum", 1)
            )
        if kind == "inventory_delta":
            if spec.get("latch", False):
                return self.ever.get(path, False)
            target = str(spec["target"])
            delta = inventory_count(info, target) - self.baseline.get(
                "inventory", {}
            ).get(target, 0)
            return delta >= int(spec.get("minimum", 1))
        if kind == "inventory_count":
            value = inventory_count(info, str(spec["target"]))
            maximum = spec.get("maximum")
            return value >= int(spec.get("minimum", 0)) and (
                maximum is None or value <= int(maximum)
            )
        if kind in {"gui_in_zone", "equipped_item"}:
            return self.ever.get(path, False)
        if kind == "voxel_count":
            maximum = spec.get("maximum")
            if maximum is None:
                return self.ever.get(path, False)
            value = self._voxel_count(info, spec)
            return int(spec.get("minimum", 0)) <= value <= int(maximum)
        if kind == "visit_sequence":
            return self.sequence_progress.get(path, 0) >= len(spec["landmarks"])
        if kind == "action_count":
            count = self.action_counts.get(str(spec["action"]), 0)
            return (
                int(spec.get("minimum", 0))
                <= count
                <= int(spec.get("maximum", 2**31 - 1))
            )
        if kind == "pitch":
            value = info.get("player_pos") or info.get("location_stats") or {}
            pitch = (
                _number(value.get("pitch", 0)) if isinstance(value, Mapping) else 0.0
            )
            return (
                float(spec.get("minimum", -90))
                <= pitch
                <= float(spec.get("maximum", 90))
            )
        raise ObjectiveSpecError(f"unsupported objective kind: {kind}")

    def _collect_evidence(
        self,
        spec: Mapping[str, Any],
        info: Mapping[str, Any],
        path: str,
        output: list[dict[str, Any]],
    ) -> None:
        kind = spec["kind"]
        if kind in {"all", "any"}:
            for index, child in enumerate(spec["conditions"]):
                self._collect_evidence(child, info, f"{path}.{index}", output)
            return
        row: dict[str, Any] = {
            "path": path,
            "kind": kind,
            "passed": self._evaluate(spec, info, path),
        }
        if kind in {"event_delta", "event_delta_while_equipped"}:
            key = (str(spec["event"]), str(spec["target"]))
            row["baseline"] = self.baseline.get("events", {}).get(key, 0.0)
            row["final"] = event_count(info, *key)
            if kind == "event_delta_while_equipped":
                slot = str(spec.get("slot", "mainhand"))
                row["matched_delta"] = self.matched_event_counts.get(path, 0.0)
                row["required_equipped_item"] = _plain_name(spec.get("equipped_item"))
                row["slot"] = slot
                row["final_equipped_item"] = equipped_item(info, slot)
        elif kind in {"inventory_delta", "inventory_count"}:
            target = str(spec["target"])
            row["baseline"] = self.baseline.get("inventory", {}).get(target)
            row["final"] = inventory_count(info, target)
            if kind == "inventory_delta" and spec.get("latch", False):
                row["observed"] = self.ever.get(path, False)
        elif kind == "voxel_count":
            row["final"] = self._voxel_count(info, spec)
        elif kind == "equipped_item":
            slot = str(spec.get("slot", "mainhand"))
            row["observed"] = self.ever.get(path, False)
            row["final"] = equipped_item(info, slot)
        elif kind == "visit_sequence":
            row["progress"] = self.sequence_progress.get(path, 0)
            row["required"] = len(spec["landmarks"])
        elif kind == "action_count":
            row["final"] = self.action_counts.get(str(spec["action"]), 0)
        elif kind == "gui_in_zone":
            row["observed"] = self.ever.get(path, False)
        output.append(row)


FULL_TASK_OBJECTIVE_ORDER_MODES = ("relation-aware", "sequential", "any-order")


def resolve_full_task_objective_order(requested: str, relation_type: str) -> str:
    """Resolve the requested policy without weakening causal evaluation."""

    if requested not in FULL_TASK_OBJECTIVE_ORDER_MODES:
        choices = ", ".join(FULL_TASK_OBJECTIVE_ORDER_MODES)
        raise ObjectiveSpecError(f"full-task objective order must be one of: {choices}")
    if relation_type not in {"causal", "thematic"}:
        raise ObjectiveSpecError(
            "full-task relation_type must be causal or thematic, "
            f"got {relation_type!r}"
        )
    if requested == "relation-aware":
        return "any-order" if relation_type == "thematic" else "sequential"
    if requested == "any-order" and relation_type != "thematic":
        raise ObjectiveSpecError(
            "full-task objective order 'any-order' is only valid for thematic tasks"
        )
    return requested


class FullTaskObjectiveTracker:
    """Track Level-1 objectives in sequential or episode-wide unordered mode.

    Sequential mode observes only the active objective and rebaselines at each
    stage. Any-order thematic mode has no active stage: every objective shares
    the episode baseline and every unfinished objective is observed each step.
    """

    _STOP_REASONS = {
        "global_budget_exhausted",
        "environment_terminated",
        "execution_error",
    }

    def __init__(
        self,
        subtasks: Sequence[Mapping[str, Any]],
        *,
        relation_type: str,
        landmarks: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        objective_order_mode: str = "relation-aware",
    ) -> None:
        if relation_type not in {"causal", "thematic"}:
            raise ObjectiveSpecError(
                "full-task relation_type must be causal or thematic, "
                f"got {relation_type!r}"
            )
        if not subtasks:
            raise ObjectiveSpecError("full-task subtasks must be non-empty")
        self.relation_type = relation_type
        self.requested_objective_order_mode = objective_order_mode
        self.objective_order_mode = resolve_full_task_objective_order(
            objective_order_mode, relation_type
        )
        self.landmarks = dict(landmarks or {})
        self.subtasks = []
        for index, item in enumerate(subtasks, 1):
            objective = item.get("objective")
            if not isinstance(objective, Mapping) or not objective:
                raise ObjectiveSpecError(
                    f"full-task subtask {index} requires a non-empty objective"
                )
            self.subtasks.append(
                {
                    "index": index,
                    "name": str(item.get("name") or f"subtask_{index}"),
                    "text": str(item.get("text") or ""),
                    "objective": deepcopy(dict(objective)),
                }
            )
        self.trackers = [
            ObjectiveTracker(item["objective"], landmarks=self.landmarks)
            for item in self.subtasks
        ]
        self.completed: list[bool] = []
        self.statuses: list[str] = []
        self.completion_steps: list[int | None] = []
        self.completion_ranks: list[int | None] = []
        self.stage_steps: list[int] = []
        self.transition_reasons: list[str | None] = []
        self.final_evidence: list[dict[str, Any] | None] = []
        self.completion_stage_indices: list[int | None] = []
        self.completed_out_of_order: list[bool | None] = []
        self.newly_completed_indices: list[int] = []
        self.active_index: int | None = None
        self.steps = 0
        self.initialized = False
        self._clear()

    def _clear(self) -> None:
        count = len(self.subtasks)
        self.completed = [False] * count
        self.statuses = ["not_started"] * count
        self.completion_steps = [None] * count
        self.completion_ranks = [None] * count
        self.stage_steps = [0] * count
        self.transition_reasons = [None] * count
        self.final_evidence = [None] * count
        self.completion_stage_indices = [None] * count
        self.completed_out_of_order = [
            None if self.objective_order_mode == "any-order" else False
            for _ in range(count)
        ]
        self.newly_completed_indices = []
        self.active_index = None
        self.steps = 0

    def reset(self, info: Mapping[str, Any]) -> None:
        self._clear()
        self.initialized = True
        if self.objective_order_mode == "any-order":
            for tracker in self.trackers:
                tracker.reset(info)
            self.statuses = ["pending"] * len(self.trackers)
        else:
            self._activate(0, info)

    def _activate(self, index: int, info: Mapping[str, Any]) -> None:
        self.active_index = index
        if not self.completed[index]:
            self.statuses[index] = "active"
        if self.objective_order_mode == "sequential":
            self.trackers[index].reset(info)

    def update(
        self,
        info: Mapping[str, Any],
        action: Mapping[str, Any] | None = None,
    ) -> bool:
        """Observe one step and return whether the current execution goal passed.

        Sequential mode observes only the active stage. Any-order mode observes
        every unfinished objective against the common episode baseline and
        returns whether all objectives have completed.
        """

        if not self.initialized:
            raise ObjectiveSpecError("full-task tracker must be reset before update")
        if self.objective_order_mode == "sequential" and self.active_index is None:
            raise ObjectiveSpecError("full-task tracker has no active stage")
        index = self.active_index
        self.steps += 1
        if index is not None:
            self.stage_steps[index] += 1
        self.newly_completed_indices = []
        observed_indices = (
            range(len(self.trackers))
            if self.objective_order_mode == "any-order"
            else (index,)
        )
        for observed_index in observed_indices:
            if observed_index is None:
                raise ObjectiveSpecError("sequential tracker has no active stage")
            if self.completed[observed_index]:
                continue
            if self.trackers[observed_index].update(info, action):
                self.completed[observed_index] = True
                self.statuses[observed_index] = "completed"
                self.completion_steps[observed_index] = self.steps
                self.completion_ranks[observed_index] = (
                    sum(rank is not None for rank in self.completion_ranks) + 1
                )
                if self.objective_order_mode == "sequential":
                    self.completion_stage_indices[observed_index] = index + 1
                    self.completed_out_of_order[observed_index] = (
                        observed_index != index
                    )
                else:
                    self.transition_reasons[observed_index] = "objective_success"
                self.final_evidence[observed_index] = deepcopy(
                    self.trackers[observed_index].evidence
                )
                self.newly_completed_indices.append(observed_index)
        if self.objective_order_mode == "any-order":
            return self.passed
        return self.completed[index]

    def advance(
        self,
        info: Mapping[str, Any],
        *,
        reason: str,
        activate_next: bool = True,
    ) -> int | None:
        """Finalize the active prompt stage and optionally activate the next."""

        if not self.initialized:
            raise ObjectiveSpecError("full-task tracker must be reset before advance")
        if self.objective_order_mode == "any-order":
            raise ObjectiveSpecError(
                "any-order full-task tracking has no instruction stages to advance"
            )
        if self.active_index is None:
            raise ObjectiveSpecError("full-task tracker has no active stage")
        index = self.active_index
        if reason == "objective_success" and not self.completed[index]:
            raise ObjectiveSpecError(
                f"cannot advance with {reason} before objective completion"
            )
        if not self.completed[index]:
            self.statuses[index] = {
                "stage_timeout": "timed_out",
                "global_budget_exhausted": "global_budget_exhausted",
                "environment_terminated": "environment_terminated",
                "execution_error": "execution_error",
            }.get(reason, "incomplete")
            self.final_evidence[index] = deepcopy(self.trackers[index].evidence)
        else:
            self.statuses[index] = "completed"
        self.transition_reasons[index] = reason
        next_index = index + 1
        self.active_index = None
        if (
            activate_next
            and reason not in self._STOP_REASONS
            and next_index < len(self.trackers)
        ):
            self._activate(next_index, info)
        return self.active_index

    def finalize(self, *, reason: str) -> None:
        """Freeze all unfinished any-order objectives at episode termination."""

        if self.objective_order_mode != "any-order":
            return
        status = {
            "global_budget_exhausted": "global_budget_exhausted",
            "environment_terminated": "environment_terminated",
            "execution_error": "execution_error",
            "all_stages_finished": "incomplete",
            "all_objectives_completed": "completed",
        }.get(reason, "incomplete")
        for index, completed in enumerate(self.completed):
            if completed:
                continue
            self.statuses[index] = status
            if self.transition_reasons[index] is None:
                self.transition_reasons[index] = reason
            self.final_evidence[index] = deepcopy(self.trackers[index].evidence)
        self.active_index = None

    @property
    def newly_completed_subtasks(self) -> list[dict[str, Any]]:
        return [
            {
                "index": index + 1,
                "name": self.subtasks[index]["name"],
                "completed_out_of_order": self.completed_out_of_order[index],
                "completion_rank": self.completion_ranks[index],
            }
            for index in self.newly_completed_indices
        ]

    @property
    def passed(self) -> bool:
        return all(self.completed)

    @property
    def evidence(self) -> dict[str, Any]:
        rows = []
        for index, item in enumerate(self.subtasks):
            objective_evidence = self.final_evidence[index]
            if self.statuses[index] in {"active", "pending"}:
                objective_evidence = self.trackers[index].evidence
            rows.append(
                {
                    "index": item["index"],
                    "name": item["name"],
                    "text": item["text"],
                    "status": self.statuses[index],
                    "completed": self.completed[index],
                    "completion_step": self.completion_steps[index],
                    "completion_rank": self.completion_ranks[index],
                    "completion_phase": (
                        "unordered_rollout"
                        if self.objective_order_mode == "any-order"
                        and self.completed[index]
                        else ("sequential_stage" if self.completed[index] else None)
                    ),
                    "completion_stage_index": self.completion_stage_indices[index],
                    "completed_out_of_order": self.completed_out_of_order[index],
                    "stage_steps": (
                        None
                        if self.objective_order_mode == "any-order"
                        else self.stage_steps[index]
                    ),
                    "transition_reason": self.transition_reasons[index],
                    "objective_evidence": objective_evidence,
                }
            )
        return {
            "success": self.passed,
            "relation_type": self.relation_type,
            "instruction_mode": (
                "unordered_level1_set"
                if self.objective_order_mode == "any-order"
                else "sequential_level1"
            ),
            "requested_objective_order_mode": self.requested_objective_order_mode,
            "objective_order_mode": self.objective_order_mode,
            "steps_observed": self.steps,
            "completed_subtasks": sum(self.completed),
            "total_subtasks": len(self.subtasks),
            "active_subtask_index": (
                self.active_index + 1 if self.active_index is not None else None
            ),
            "completion_order": [
                {
                    "rank": self.completion_ranks[index],
                    "index": index + 1,
                    "name": self.subtasks[index]["name"],
                    "completion_step": self.completion_steps[index],
                }
                for index in sorted(
                    (
                        index
                        for index, rank in enumerate(self.completion_ranks)
                        if rank is not None
                    ),
                    key=lambda item: self.completion_ranks[item],
                )
            ],
            "subtasks": rows,
        }

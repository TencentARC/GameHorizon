"""Resolve installed resources without relying on a checkout or current directory."""

from __future__ import annotations

from collections import Counter
import hashlib
from importlib.resources import files
import json
from pathlib import Path

from .composition import _load_explicit_composition, CompositionConfigError
from .objectives import ObjectiveTracker, resolve_full_task_objective_order
from .prompt_audit import audit_prompt

PROMPT_SHA256 = "51507a299b101996759b15783156308f27357606837890ccd56d167440d3824c"
DEFAULT_TASK = "ins_plan_test_0029"
PROTOCOL = {
    "name": "gemini_r6_l1",
    "prompt_sha256": PROMPT_SHA256,
    "full_task_context": "ledger",
    "level2_context_mode": "exclude",
    "working_memory_mode": "hybrid_v1",
    "semantic_repair_limit": 1,
    "action_chunk": 1,
    "history_num": 2,
    "temperature": 0.2,
    "max_tokens": 2048,
    "timeout": 120.0,
    "max_retries": 5,
    "max_steps": 400,
    "fps": 20,
    "seed": 19961103,
    "full_task_objective_order": "relation-aware",
    "annotation_hold_seconds": 2.0,
}


def data_root():
    return files("gamehorizon_online.data")


def prompt_text() -> str:
    return data_root().joinpath("r6_prompt.txt").read_text(encoding="utf-8")


def suite() -> dict:
    return json.loads(data_root().joinpath("suite.json").read_text(encoding="utf-8"))


def task_names() -> tuple[str, ...]:
    return tuple(suite()["tasks"])


def task_data(name: str) -> dict:
    if name not in task_names():
        raise CompositionConfigError(f"Unknown task: {name}")
    return json.loads(
        data_root().joinpath("tasks", f"{name}.json").read_text(encoding="utf-8")
    )


def task_digest(name: str) -> str:
    return hashlib.sha256(
        json.dumps(
            task_data(name), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def load_task(name: str):
    # The loader only uses this relative path for metadata and error messages.
    return _load_explicit_composition(Path("tasks") / f"{name}.json", task_data(name))


def select_tasks(name: str) -> tuple[str, ...]:
    if name == "all":
        return task_names()
    if name not in task_names():
        raise CompositionConfigError(f"Unknown task: {name}")
    return (name,)


def validate_tasks(names: tuple[str, ...]) -> dict:
    prompt = prompt_text()
    if hashlib.sha256(prompt.encode()).hexdigest() != PROMPT_SHA256:
        raise ValueError(
            "The packaged R6 prompt differs from the frozen experiment prompt"
        )
    audit = audit_prompt(prompt)
    if not audit["task_independent"]:
        raise ValueError(f"R6 prompt audit failed: {audit['failures']}")
    from .composition import build_subtask_cases, build_full_task_case

    counts = Counter()
    rows = []
    frozen = suite()["tasks"]
    for name in names:
        if task_digest(name) != frozen[name]["sha256"]:
            raise ValueError(
                f"Task configuration differs from the frozen protocol: {name}"
            )
        composition = load_task(name)
        if composition.name != name:
            raise ValueError(f"Task name mismatch: {name}")
        ObjectiveTracker(composition.scene_assertion, landmarks=composition.landmarks)
        cases = build_subtask_cases(composition)
        build_full_task_case(composition)
        for case in cases:
            ObjectiveTracker(case.target.objective, landmarks=case.landmarks)
        counts[composition.relation_type] += 1
        rows.append(
            {
                "name": name,
                "relation_type": composition.relation_type,
                "subtasks": len(cases),
                "full_task_max_steps": 400 * len(cases),
                "objective_order": resolve_full_task_objective_order(
                    "relation-aware", composition.relation_type
                ),
            }
        )
    if names == task_names() and (
        len(rows),
        sum(row["subtasks"] for row in rows),
        dict(counts),
    ) != (20, 62, {"causal": 10, "thematic": 10}):
        raise ValueError(
            "Expected 20 tasks (10 causal, 10 thematic) and 62 isolated cases"
        )
    return {
        "valid": True,
        "tasks": len(rows),
        "isolated_subtasks": sum(row["subtasks"] for row in rows),
        "relations": dict(counts),
        "prompt_sha256": PROMPT_SHA256,
        "episodes": rows,
    }

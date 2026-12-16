"""Serial suite execution with per-episode checkpointing and frozen R6 settings."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .composition import build_full_task_case, build_subtask_cases
from .reports import (
    artifacts_complete,
    portable_row,
    summarize,
    write_json,
    write_scene_report,
)
from .resources import PROTOCOL, load_task, task_digest, validate_tasks


def endpoint_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("VLM_BASE_URL must be an HTTP(S) API base URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "Provide credentials only through VLM_API_KEY, not inside VLM_BASE_URL"
        )
    return value.rstrip("/")


def model_settings() -> dict[str, str]:
    from .agent import _resolve_api_format

    required = ("VLM_BASE_URL", "VLM_API_KEY", "VLM_MODEL")
    values = {name: os.environ.get(name, "").strip() for name in required}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError("Set " + ", ".join(missing) + " before running episodes")
    base_url = endpoint_url(values["VLM_BASE_URL"])
    return {
        "base_url": base_url,
        "api_key": values["VLM_API_KEY"],
        "model": values["VLM_MODEL"],
        "api_format": _resolve_api_format(base_url, os.environ.get("VLM_API_FORMAT", "auto")),
    }


def run_scene(
    name: str,
    *,
    output_dir: Path,
    mode: str,
    model: str,
    base_url: str,
    api_key: str,
    resume: bool,
    api_format: str = "auto",
    max_steps: int = 400,
    validate_only: bool = False,
    raise_on_error: bool = False,
) -> bool:
    from . import runtime
    from .agent import VlmActionAgent, _resolve_api_format
    from .simulator import make_callbacks, make_env, runtime_metadata

    composition = load_task(name)
    cases = build_subtask_cases(composition)
    full_case = build_full_task_case(composition)
    scene_dir = output_dir / "scenes" / name
    protocol = {
        **PROTOCOL,
        "max_steps": max_steps,
        "full_task_max_steps": max_steps * len(cases),
    }
    identity = {
        "protocol": protocol,
        "task_sha256": task_digest(name),
        "model": model,
        "base_url": base_url,
    }
    api_format = _resolve_api_format(base_url, api_format)
    if api_format != "openai":
        identity["api_format"] = api_format
    manifest_path = scene_dir / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise ValueError(
                f"Results already exist for {name}; use --resume or a different output directory"
            )
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["identity"] != identity:
            raise ValueError(
                f"Cannot resume {name}: model, endpoint, task or protocol changed"
            )
    rows = (
        runtime._load_completed(scene_dir / "rollout_results.jsonl") if resume else {}
    )
    selected = []
    if mode in {"isolated", "both"}:
        selected.extend((case, False) for case in cases)
    if mode in {"full", "both"}:
        selected.append((full_case, True))

    def reusable(case, full):
        row = rows.get(f"{name}::{case.case_id}")
        if not artifacts_complete(row, scene_dir):
            return False
        return not full or runtime._full_task_objective_order_matches(
            row, "sequential" if composition.relation_type == "causal" else "any-order"
        )

    pending = [(case, full) for case, full in selected if not reusable(case, full)]
    if not validate_only and not pending:
        report = write_scene_report(
            composition,
            [rows[f"{name}::{c.case_id}"] for c, _ in selected],
            scene_dir,
            mode,
        )
        return report["execution_completed"]

    environment = runtime_metadata()
    scene_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "identity": identity,
        "composition": name,
        "source": dict(composition.source or {}),
        "relation_type": composition.relation_type,
        "mode": mode,
        "runtime": environment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frozen_budget": max_steps == 400,
        "cases": [c.as_dict() for c in cases],
        "full_task_case": full_case.as_dict(),
        "vlm": protocol,
    }
    write_json(manifest_path, manifest)
    commands, telemetry = make_callbacks(
        runtime._telemetry_voxel_range(composition.landmarks)
    )
    env = make_env(commands, telemetry)
    agent = None
    try:
        # Revalidate the current simulator even when resuming existing episodes.
        runtime._validate_scene(composition, cases, env, commands, telemetry, scene_dir)
        if validate_only:
            return True
        agent = VlmActionAgent(
            env=env,
            base_url=base_url,
            api_key=api_key,
            model=model,
            api_format=api_format,
            max_tokens=2048,
            action_chunk=1,
            history_num=2,
            temperature=0.2,
            timeout=120,
            max_retries=5,
            prompt_profile="r6",
            full_task_context="ledger",
            level2_context_mode="exclude",
            working_memory_mode="hybrid_v1",
            semantic_repair_limit=1,
            trace_path=scene_dir / "vlm_trace.jsonl",
        )
        manifest["prompt"] = agent.prompt_metadata
        write_json(manifest_path, manifest)
        for case, full in pending:
            print(f"Running {name}::{case.case_id}", flush=True)
            agent.consume_stats()
            if full:
                agent.configure_single_action_prompt("r6", reset_state=True)
                telemetry.voxel_range = list(runtime._full_task_voxel_range(case))
                result = runtime._run_full_task_case(
                    case,
                    env=env,
                    commands=commands,
                    telemetry=telemetry,
                    agent=agent,
                    output_dir=scene_dir,
                    stage_max_steps=max_steps,
                    full_task_max_steps=max_steps * len(cases),
                    objective_order_mode="relation-aware",
                    fps=20,
                    annotate_video=True,
                    annotation_hold_seconds=2.0,
                    agent_label=model,
                )
            else:
                telemetry.voxel_range = list(
                    runtime._rollout_voxel_range(case.target.objective)
                )
                result = runtime._run_case(
                    case,
                    env=env,
                    commands=commands,
                    telemetry=telemetry,
                    agent=agent,
                    output_dir=scene_dir,
                    max_steps=max_steps,
                    fps=20,
                    annotate_video=True,
                    annotation_hold_seconds=2.0,
                    agent_label=model,
                    level2_task=composition.level2_text,
                )
            result["vlm_stats"] = agent.consume_stats()
            manifest["api_format"] = agent.api_format
            manifest["vlm_effective_parameters"] = result["vlm_stats"].get("server_parameters", {})
            write_json(manifest_path, manifest)
            result["vlm_prompt"] = agent.prompt_metadata
            result = portable_row(result, scene_dir)
            runtime._append_jsonl(scene_dir / "rollout_results.jsonl", result)
            rows[result["case_key"]] = result
            write_scene_report(
                composition,
                [rows[f"{name}::{c.case_id}"] for c, _ in selected
                 if f"{name}::{c.case_id}" in rows],
                scene_dir, mode,
            )
            if raise_on_error and result.get("error"):
                raise RuntimeError(result["error"])
            if result.get("error") and (case, full) != pending[-1]:
                env.close()
                env = make_env(commands, telemetry)
                agent.env = env
    finally:
        env.close()
        if agent is not None:
            agent.client.close()
    report = write_scene_report(
        composition,
        [rows[f"{name}::{c.case_id}"] for c, _ in selected],
        scene_dir,
        mode,
    )
    return report["execution_completed"]


def run_suite(
    names: tuple[str, ...],
    *,
    output_dir: Path,
    mode: str,
    model: str,
    base_url: str,
    api_key: str,
    resume: bool,
    api_format: str = "auto",
    max_steps: int = 400,
) -> bool:
    from .agent import _resolve_api_format

    validate_tasks(names)
    base_url = endpoint_url(base_url)
    _resolve_api_format(base_url, api_format)
    output_dir = output_dir.resolve()
    if max_steps < 1:
        raise ValueError("--max-steps must be positive")
    complete = True
    for name in names:
        complete = (
            run_scene(
                name,
                output_dir=output_dir,
                mode=mode,
                model=model,
                base_url=base_url,
                api_key=api_key,
                resume=resume,
                api_format=api_format,
                max_steps=max_steps,
            )
            and complete
        )
    summarize(output_dir)
    return complete

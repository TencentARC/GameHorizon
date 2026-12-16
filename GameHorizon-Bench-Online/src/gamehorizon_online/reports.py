"""Portable scene reports and aggregate tables; no simulator dependency."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

ARTIFACT_KEYS = ("video", "annotated_video", "step_trace")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def artifact_path(scene_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else scene_dir / path


def artifacts_complete(row: dict | None, scene_dir: Path) -> bool:
    return bool(
        row
        and row.get("error") is None
        and isinstance(row.get("objective_evidence"), dict)
        and all(
            isinstance(row.get(key), str)
            and artifact_path(scene_dir, row[key]).is_file()
            for key in ARTIFACT_KEYS
        )
    )


def portable_row(row: dict, scene_dir: Path) -> dict:
    result = dict(row)
    for key in ARTIFACT_KEYS:
        if result.get(key):
            result[key] = str(Path(result[key]).relative_to(scene_dir))
    return result


def source_label(composition) -> str:
    source = composition.source or {}
    return str(source.get("dataset") or "unspecified")


def write_scene_report(
    composition, rows: list[dict], scene_dir: Path, mode: str
) -> dict:
    episodes = []
    for row in rows:
        evidence = row.get("objective_evidence") or {}
        full = row["case_id"] == "full_task"
        passed = evidence.get("success") is True
        episodes.append(
            {
                **row,
                "evaluation_type": "full_task" if full else "isolated_subtask",
                "execution_completed": artifacts_complete(row, scene_dir),
                "objective_passed": passed,
                "completed_subtasks": evidence.get("completed_subtasks", int(passed)),
                "total_subtasks": len(composition.subtasks) if full else 1,
            }
        )
    isolated = [row for row in episodes if row["case_id"] != "full_task"]
    full = next((row for row in episodes if row["case_id"] == "full_task"), None)
    report = {
        "schema_version": 1,
        "composition": composition.name,
        "relation_type": composition.relation_type,
        "source": dict(composition.source or {}),
        "evaluation_scope": mode,
        "execution_completed": all(row["execution_completed"] for row in episodes),
        "subtasks": isolated,
        "full_task": full,
    }
    write_json(scene_dir / "results.json", report)
    fields = [
        "case_key",
        "evaluation_type",
        "execution_completed",
        "objective_passed",
        "completed_subtasks",
        "total_subtasks",
        "steps",
        "video",
        "annotated_video",
        "step_trace",
        "error",
    ]
    with (scene_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(episodes)
    lines = [
        f"# {composition.name}",
        "",
        f"- Relation: {composition.relation_type}",
        f"- Source: {source_label(composition)}",
        f"- Evaluation: {mode}",
        "",
        "| Episode | Execution | Objective | Progress | Video | Trace |",
        "|---|---|---|---|---|---|",
    ]
    for row in episodes:
        video = row.get("annotated_video") or row.get("video")
        trace = row.get("step_trace")
        lines.append(
            f"| {row['case_id']} | {'OK' if row['execution_completed'] else 'ERROR'} | "
            f"{'PASS' if row['objective_passed'] else 'FAIL'} | {row['completed_subtasks']}/{row['total_subtasks']} | "
            f"{('[video](' + video + ')') if video else '—'} | {('[trace](' + trace + ')') if trace else '—'} |"
        )
    (scene_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def summarize(output_dir: Path) -> dict:
    reports = sorted((output_dir / "scenes").glob("*/results.json"))
    if not reports:
        raise ValueError(f"No scene results found in {output_dir / 'scenes'}")
    episodes = []
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = list(report["subtasks"])
        if report.get("full_task"):
            rows.append(report["full_task"])
        for row in rows:
            row = dict(row)
            # Resolve against the current copy, so relocation does not invalidate reports.
            row["execution_completed"] = artifacts_complete(row, path.parent)
            row["composition"] = report["composition"]
            row["relation_type"] = report["relation_type"]
            for key in ARTIFACT_KEYS:
                if row.get(key):
                    row[key] = str((path.parent / row[key]).relative_to(output_dir))
            episodes.append(row)
    groups = defaultdict(list)
    for row in episodes:
        groups[(row["evaluation_type"], row["relation_type"])].append(row)
        groups[(row["evaluation_type"], "all")].append(row)
    totals = []
    for (kind, relation), rows in sorted(groups.items()):
        passed = sum(
            row["execution_completed"] and row["objective_passed"] for row in rows
        )
        totals.append(
            {
                "evaluation_type": kind,
                "relation_type": relation,
                "episodes": len(rows),
                "execution_completed": sum(row["execution_completed"] for row in rows),
                "objective_passed": passed,
                "success_rate": passed / len(rows),
                "average_progress": sum(
                    row["completed_subtasks"] / row["total_subtasks"] for row in rows
                )
                / len(rows),
                "steps": sum(row.get("steps", 0) for row in rows),
                "model_calls": sum(
                    (row.get("vlm_stats") or {}).get("model_calls", 0) for row in rows
                ),
                "parse_failures": sum(
                    (row.get("vlm_stats") or {}).get("parse_failures", 0)
                    for row in rows
                ),
                "request_retries": sum(
                    (row.get("vlm_stats") or {}).get("request_retries", 0)
                    for row in rows
                ),
            }
        )
    result = {
        "schema_version": 1,
        "scenes": len(reports),
        "episodes": len(episodes),
        "groups": totals,
    }
    write_json(output_dir / "summary.json", result)
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(totals[0]))
        writer.writeheader()
        writer.writerows(totals)
    lines = [
        "# Gemini R6 evaluation",
        "",
        "| Mode | Relation | Executed | Passed | Success | Average progress |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in totals:
        lines.append(
            f"| {row['evaluation_type']} | {row['relation_type']} | {row['execution_completed']}/{row['episodes']} | "
            f"{row['objective_passed']} | {row['success_rate']:.1%} | {row['average_progress']:.1%} |"
        )
    lines.extend(["", "| Scene | Report |", "|---|---|"])
    for path in reports:
        lines.append(
            f"| {path.parent.name} | [report]({(path.parent / 'report.md').relative_to(output_dir)}) |"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result

"""Command line entry point. Listing and validation never import the simulator."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .resources import (
    DEFAULT_TASK,
    load_task,
    select_tasks,
    task_names,
    validate_tasks,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gamehorizon-online", description="GameHorizon online Minecraft benchmark"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the 20 packaged task definitions")
    validate = sub.add_parser(
        "validate", help="Check the frozen protocol and task definitions offline"
    )
    validate.add_argument("--task", default="all")
    validate.add_argument(
        "--simulator",
        action="store_true",
        help="Also check actual scene resets in MineStudio",
    )
    validate.add_argument("--output-dir", type=Path, default=Path("output/validation"))
    serial = sub.add_parser("run", help="Run Minecraft episodes serially")
    parallel = sub.add_parser("run-parallel", help="Run scenes across local Linux workers")
    for run, output in ((serial, "output/online"), (parallel, "output/parallel")):
        run.add_argument("--task", default=DEFAULT_TASK, help="Task name, or all")
        run.add_argument("--mode", choices=("full", "isolated", "both"), default="full")
        run.add_argument("--output-dir", type=Path, default=Path(output))
        run.add_argument(
            "--resume",
            action="store_true",
            help="Reuse completed episodes with matching protocol and artifacts",
        )
        run.add_argument(
            "--max-steps",
            type=int,
            default=400,
            help="Per-subtask budget (values other than 400 are smoke runs)",
        )
    parallel.add_argument("--workers", type=int, default=2, help="Worker count (1–10)")
    parallel.add_argument("--display-start", type=int, default=100)
    parallel.add_argument("--port-start", type=int, default=19000, help="First Malmo base port")
    summary = sub.add_parser(
        "summarize", help="Rebuild aggregate JSON, CSV and Markdown tables"
    )
    summary.add_argument("--output-dir", type=Path, default=Path("output/online"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            for name in task_names():
                task = load_task(name)
                print(f"{name}\t{task.relation_type}\t{len(task.subtasks)}")
        elif args.command == "validate":
            names = select_tasks(args.task)
            result = validate_tasks(names)
            if args.simulator:
                from .runner import run_scene

                for name in names:
                    run_scene(
                        name,
                        output_dir=args.output_dir.resolve(),
                        mode="full",
                        model="",
                        base_url="",
                        api_key="",
                        resume=True,
                        validate_only=True,
                    )
                result["simulator_validated"] = True
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command in {"run", "run-parallel"}:
            from .runner import model_settings, run_suite

            names = select_tasks(args.task)
            options = {
                **model_settings(),
                "output_dir": args.output_dir,
                "mode": args.mode,
                "resume": args.resume,
                "max_steps": args.max_steps,
            }
            if args.command == "run":
                ok = run_suite(names, **options)
            else:
                from .parallel import run_parallel

                ok = run_parallel(
                    names,
                    **options,
                    workers=args.workers,
                    display_start=args.display_start,
                    port_start=args.port_start,
                )
            report = args.output_dir.resolve() / "summary.md"
            if report.is_file():
                print(f"Reports: {report}")
            return 0 if ok else 1
        else:
            from .reports import summarize

            print(
                json.dumps(
                    summarize(args.output_dir.resolve()), ensure_ascii=False, indent=2
                )
            )
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        message = str(exc)
        secret = os.environ.get("VLM_API_KEY", "").strip()
        if secret:
            message = message.replace(secret, "[redacted]")
        print(f"Error: {message}", file=sys.stderr)
        return 2
    return 0

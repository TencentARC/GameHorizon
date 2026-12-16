"""Local scene scheduling across independent MineStudio workers."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import BinaryIO

from .reports import artifacts_complete, summarize, write_json
from .resources import load_task, validate_tasks

PORT_STRIDE = 4000


@dataclass
class WorkerSlot:
    number: int
    display: int
    port: int
    directory: Path
    logs: Path
    xvfb: subprocess.Popen
    xvfb_log: BinaryIO
    process: subprocess.Popen | None = None
    log: BinaryIO | None = None
    log_path: Path | None = None
    log_start: int = 0
    scene: str | None = None
    attempt: int = 0
    phase: str = "idle"

    def state(self) -> dict:
        return {
            "slot": self.number,
            "display": f":{self.display}",
            "port": self.port,
            "pid": self.process.pid if self.process is not None else None,
            "scene": self.scene,
            "attempt": self.attempt,
            "phase": self.phase,
        }


def scene_jobs(names):
    return sorted(names, key=lambda name: (-len(load_task(name).subtasks), name))


def read_rows(output):
    rows = {}
    for scene in (output / "scenes").glob("*"):
        checkpoint = scene / "rollout_results.jsonl"
        if not checkpoint.exists():
            continue
        for line in checkpoint.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue  # A worker may currently be appending the last line.
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            rows[row["case_key"]] = {
                **row, "execution_completed": artifacts_complete(row, scene)
            }
    return rows


def fatal_error(message):
    message = message.lower()
    return any(word in message for word in (
        "authenticationerror", "permissiondeniederror", "error code: 401",
        "error code: 403", "http 401", "http 403", "model_not_found",
        "model not found", "insufficient_quota", "insufficient balance",
        "outofmemoryerror", "cannot allocate memory", "requested model",
        "no space left on device",
    ))


def audit(output, names, mode, decode=False):
    from .composition import build_subtask_cases
    expected = set()
    for name in names:
        if mode in {"both", "isolated"}:
            expected.update(f"{name}::{c.case_id}" for c in build_subtask_cases(load_task(name)))
        if mode in {"both", "full"}:
            expected.add(f"{name}::full_task")
    rows = read_rows(output)
    failed = [{"case_key": key, "error": rows[key].get("error")}
              for key in sorted(expected & rows.keys()) if not rows[key]["execution_completed"]]
    video_errors = []
    if decode:
        import av
        for key in sorted(expected & rows.keys()):
            row = rows[key]
            if not row["execution_completed"]:
                continue
            scene = output / "scenes" / key.split("::", 1)[0]
            try:
                trace = [json.loads(line) for line in (scene / row["step_trace"]).read_text().splitlines()]
                if [entry["frame_index"] for entry in trace] != list(range(row["frame_count"])):
                    raise ValueError("step trace does not match frame count")
                for kind in ("video", "annotated_video"):
                    with av.open(scene / row[kind]) as container:
                        video = container.streams.video[0]
                        if (video.width, video.height) != (640, 360) or float(video.average_rate) != 20:
                            raise ValueError(f"{kind}: unexpected resolution or FPS")
                        count = sum(1 for _ in container.decode(video=0))
                    expected_frames = row["frame_count"] + (40 if kind == "annotated_video" else 0)
                    if count != expected_frames:
                        raise ValueError(f"{kind}: {count} frames, expected {expected_frames}")
            except Exception as exc:
                video_errors.append({"case_key": key, "error": str(exc)})
    result = {"expected_episodes": len(expected), "unique_episodes": len(rows),
              "execution_completed": sum(rows.get(key, {}).get("execution_completed", False) for key in expected),
              "missing": sorted(expected - rows.keys()), "unexpected": sorted(rows.keys() - expected),
              "execution_failures": failed,
              "video_errors": video_errors,
              "objective_failures": [key for key in sorted(expected & rows.keys())
                                     if rows[key]["execution_completed"] and not (rows[key].get("objective_evidence") or {}).get("success")]}
    write_json(output / "final_audit.json", result)
    return result


def _check_runtime() -> Path:
    if platform.system() != "Linux":
        raise RuntimeError("Parallel Minecraft execution requires Linux")
    if shutil.which("Xvfb") is None:
        raise RuntimeError("Install Xvfb before starting parallel workers")
    from .simulator import runtime_metadata

    runtime_metadata()
    engine_root = os.environ.get("MINESTUDIO_DIR")
    if not engine_root:
        raise ValueError("Set MINESTUDIO_DIR to the prepared MineStudio directory")
    engine = Path(engine_root).expanduser().resolve() / "engine"
    if not (engine / "build/libs/mcprec-6.13.jar").is_file():
        raise ValueError("Prepare the shared MineStudio engine with scripts/prepare_simulator.py")
    return engine


def _send_group(process: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _stop_process(process: subprocess.Popen, signum: int = signal.SIGTERM) -> None:
    # The game can outlive the Python worker that launched it.
    _send_group(process, signum)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        _send_group(process, signal.SIGKILL)
        process.wait()


def _display_socket(display: int) -> Path:
    return Path(f"/tmp/.X11-unix/X{display}")


def _display_in_use(display: int) -> bool:
    return _display_socket(display).exists() or Path(f"/tmp/.X{display}-lock").exists()


def _start_slot(number, display, port, workspace, output, engine) -> WorkerSlot:
    directory = workspace / f"worker-{number:02d}"
    for name in ("tmp", "minestudio", "home"):
        (directory / name).mkdir(parents=True)
    (directory / "minestudio/engine").symlink_to(engine, target_is_directory=True)

    logs = output / "workers" / directory.name
    (logs / "malmo").mkdir(parents=True, exist_ok=True)
    xvfb_log = (logs / "xvfb.log").open("ab", buffering=0)
    try:
        xvfb = subprocess.Popen(
            ["Xvfb", f":{display}", "-screen", "0", "1280x720x24",
             "+extension", "GLX", "-nolisten", "tcp"],
            stdout=xvfb_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    except BaseException:
        xvfb_log.close()
        raise
    return WorkerSlot(number, display, port, directory, logs, xvfb, xvfb_log)


def _start_scene(slot: WorkerSlot, output, mode, max_steps, settings) -> None:
    directory = slot.directory
    java_options = (
        "-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:MinHeapFreeRatio=10 "
        f'-XX:MaxHeapFreeRatio=20 "-Djava.io.tmpdir={directory / "tmp"}" '
        f'"-Duser.home={directory / "home"}"'
    )
    env = {
        **os.environ,
        "VLM_BASE_URL": settings["base_url"],
        "VLM_API_KEY": settings["api_key"],
        "VLM_MODEL": settings["model"],
        "VLM_API_FORMAT": settings["api_format"],
        "PYTHONUNBUFFERED": "1",
        "DISPLAY": f":{slot.display}",
        "TMPDIR": str(directory / "tmp"),
        "MINESTUDIO_DIR": str(directory / "minestudio"),
        "MALMO_MINECRAFT_OUTPUT_LOGDIR": str(slot.logs / "malmo"),
        "GAMEHORIZON_ONLINE_WORKER_PORT": str(slot.port),
        "JAVA_TOOL_OPTIONS": f'{os.environ.get("JAVA_TOOL_OPTIONS", "")} {java_options}'.strip(),
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "MINESTUDIO_GPU_RENDER": "0",
        **dict.fromkeys(("LP_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1"),
    }
    command = [
        sys.executable, "-m", "gamehorizon_online.parallel", "--output-dir", str(output),
        "--scene", slot.scene, "--mode", mode, "--max-steps", str(max_steps),
    ]
    slot.log_path = slot.logs / f"{slot.scene}.attempt-{slot.attempt}.log"
    # Keep earlier logs when resuming, but diagnose only this execution.
    log = slot.log_path.open("ab", buffering=0)
    slot.log_start = log.tell()
    try:
        slot.process = subprocess.Popen(
            command, env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except BaseException:
        log.close()
        raise
    slot.log = log
    slot.phase = "running"
    print(f":{slot.display} {slot.scene} attempt {slot.attempt} pid={slot.process.pid}", flush=True)


def run_parallel(
    names: tuple[str, ...],
    *,
    output_dir: Path,
    mode: str,
    model: str,
    base_url: str,
    api_key: str,
    api_format: str,
    resume: bool,
    max_steps: int,
    workers: int,
    display_start: int,
    port_start: int,
) -> bool:
    if not 1 <= workers <= 10:
        raise ValueError("--workers must be between 1 and 10")
    if max_steps < 1 or display_start < 0:
        raise ValueError("--max-steps must be positive and --display-start cannot be negative")
    if not 1024 <= port_start <= 65536 - PORT_STRIDE * workers:
        raise ValueError("--port-start must leave a valid Malmo port range for each worker")
    validate_tasks(names)
    engine = _check_runtime()
    settings = {"model": model, "base_url": base_url, "api_key": api_key, "api_format": api_format}
    identity = {
        "model": model, "base_url": base_url, "api_format": api_format,
        "tasks": list(names), "mode": mode, "max_steps": max_steps,
    }
    output = output_dir.resolve()
    control = output / ".control"
    control.mkdir(parents=True, exist_ok=True)

    import fcntl

    with (control / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"A parallel run already owns {output}") from exc
        manifest = output / "run_manifest.json"
        if manifest.exists():
            if not resume:
                raise ValueError("Run already exists; use --resume or a new output directory")
            if json.loads(manifest.read_text(encoding="utf-8"))["identity"] != identity:
                raise ValueError("Cannot resume: model, endpoint, transport, tasks, mode or budget changed")
        else:
            if (output / "scenes").exists():
                raise ValueError("Use a separate output directory for the parallel run")
            write_json(manifest, {
                "identity": identity,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "frozen_budget": max_steps == 400,
            })
        with TemporaryDirectory(prefix="gamehorizon-online-workers-") as workspace:
            return _coordinate(
                names, output, engine, Path(workspace), settings, mode, max_steps,
                workers, display_start, port_start,
            )


def _coordinate(names, output, engine, workspace, settings, mode, max_steps,
                workers, display_start, port_start) -> bool:
    pending = deque(scene_jobs(names))
    expected = sum(
        (len(load_task(name).subtasks) if mode in {"both", "isolated"} else 0)
        + (mode in {"both", "full"}) for name in names
    )
    slots = []
    done = []
    failures = []
    interrupted = False
    fatal = None

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    def snapshot(status):
        rows = read_rows(output)
        write_json(output / "run_state.json", {
            "status": status,
            "pid": os.getpid(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "workers": [slot.state() for slot in slots],
            "pending": list(pending),
            "completed_scenes": done,
            "failed_scenes": failures,
            "episodes_recorded": len(rows),
            "execution_completed": sum(row["execution_completed"] for row in rows.values()),
            "expected_episodes": expected,
            "fatal_error": fatal,
        })
        write_json(output / "progress.json", {"episodes": list(rows.values())})

    handlers = {signum: signal.signal(signum, interrupt)
                for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        snapshot("starting")
        display = display_start
        for number in range(min(workers, len(names))):
            if interrupted:
                break
            while _display_in_use(display):
                display += 1
            slot = _start_slot(number, display, port_start + PORT_STRIDE * number,
                               workspace, output, engine)
            slots.append(slot)
            deadline = time.monotonic() + 15
            while not interrupted:
                if slot.xvfb.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Xvfb :{display} failed; see {slot.logs / 'xvfb.log'}")
                if _display_socket(display).exists():
                    break
                time.sleep(0.2)
            display += 1

        while not (interrupted or fatal):
            for slot in slots:
                if slot.xvfb.poll() is not None:
                    fatal = f"Display :{slot.display} exited unexpectedly"
                    break
                code = slot.process.poll() if slot.process is not None else None
                if code is not None:
                    _stop_process(slot.process)
                    slot.log.close()
                    slot.process = slot.log = None
                    if code == 0:
                        done.append(slot.scene)
                        slot.scene, slot.phase = None, "idle"
                    else:
                        with slot.log_path.open("rb") as log:
                            log.seek(max(slot.log_start, slot.log_path.stat().st_size - 12000))
                            message = log.read().decode("utf-8", errors="replace")
                        message = message.replace(settings["api_key"], "[redacted]")
                        if code in {-9, 137} or fatal_error(message):
                            fatal = f"{slot.scene} exited {code}: {message[-3000:]}"
                            break
                        if slot.attempt == 1:
                            slot.phase = "retry"
                        else:
                            failures.append({"scene": slot.scene, "exit_code": code,
                                             "error": message[-3000:]})
                            slot.scene, slot.phase = None, "failed"

                if slot.process is None and not interrupted:
                    if slot.phase == "retry":
                        slot.attempt += 1
                    elif pending:
                        slot.scene, slot.attempt = pending.popleft(), 1
                    else:
                        continue
                    _start_scene(slot, output, mode, max_steps, settings)
            snapshot("running")
            if not pending and all(slot.process is None for slot in slots):
                break
            if not (interrupted or fatal):
                time.sleep(5)
    except Exception as exc:
        fatal = str(exc).replace(settings["api_key"], "[redacted]")
    finally:
        try:
            for slot in slots:
                if slot.process is not None:
                    _stop_process(slot.process, signal.SIGINT)
                    slot.log.close()
                    slot.process = None
                _stop_process(slot.xvfb)
                slot.xvfb_log.close()
                slot.phase = "stopped"
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)

    if any((output / "scenes").glob("*/results.json")):
        summarize(output)
    result = audit(output, names, mode, decode=True)
    complete = (
        not fatal and not failures and not result["video_errors"]
        and result["execution_completed"] == expected
    )
    status = "interrupted" if interrupted else "completed" if complete else "failed"
    snapshot(status)
    print(f"{status}: {result['execution_completed']}/{expected} episodes", flush=True)
    if fatal:
        print(f"Error: {fatal}", file=sys.stderr)
    return status == "completed"


def _worker_main() -> int:
    from .runner import model_settings, run_scene

    parser = argparse.ArgumentParser(description="Internal GameHorizon scene worker")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--mode", choices=("full", "isolated", "both"), required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    args = parser.parse_args()
    try:
        return 0 if run_scene(
            args.scene, output_dir=args.output_dir, mode=args.mode,
            **model_settings(), resume=True, max_steps=args.max_steps, raise_on_error=True,
        ) else 1
    except Exception as exc:
        secret = os.environ.get("VLM_API_KEY", "").strip()
        message = str(exc).replace(secret, "[redacted]") if secret else str(exc)
        print(f"{type(exc).__name__}: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_worker_main())

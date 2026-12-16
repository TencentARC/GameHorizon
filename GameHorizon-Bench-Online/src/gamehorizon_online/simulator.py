"""Lazy adapter for the external MineStudio 1.1.6 runtime."""

from __future__ import annotations

from importlib import metadata
import os
import platform
from typing import Any, Sequence


def runtime_metadata() -> dict:
    if platform.system() != "Linux":
        raise RuntimeError(
            "Minecraft execution uses Linux, MineStudio 1.1.6, Java 8 and an X display; offline validation works here"
        )
    try:
        version = metadata.version("minestudio")
        from minestudio.simulator import MinecraftSim
        from minestudio.simulator.entry import CameraConfig  # noqa: F401
    except (ImportError, metadata.PackageNotFoundError) as exc:
        raise RuntimeError(
            "Install the simulator extra in the documented Python 3.10 environment"
        ) from exc
    if version != "1.1.6" or not callable(
        getattr(MinecraftSim, "env_action_to_agent_action", None)
    ):
        raise RuntimeError(
            f"R6 reproduction requires MineStudio 1.1.6; detected {version}"
        )
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "minestudio_version": version,
    }


def make_callbacks(voxel_range: Sequence[int]):
    from minestudio.simulator.callbacks import CommandsCallback, MinecraftCallback

    class ObjectiveTelemetryCallback(MinecraftCallback):
        def __init__(self):
            super().__init__()
            self.voxel_range = list(voxel_range)
            self.last_action = {}

        def before_reset(self, sim, reset_flag: bool) -> bool:
            self.last_action = {}
            return reset_flag

        def before_step(self, sim, action):
            self.last_action = dict(action)
            action["voxels"] = self.voxel_range
            return action

    return CommandsCallback([]), ObjectiveTelemetryCallback()


def make_env(commands: Any, telemetry: Any):
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import CameraConfig
    if (worker_port := os.environ.get("GAMEHORIZON_ONLINE_WORKER_PORT")):
        from minestudio.simulator.minerl.env.malmo import InstanceManager
        InstanceManager.configure_malmo_base_port(int(worker_port))

    env = MinecraftSim(
        action_type="agent",
        seed=19961103,
        obs_size=(640, 360),
        render_size=(640, 360),
        camera_config=CameraConfig(
            camera_binsize=1,
            camera_maxval=10,
            camera_mu=20,
            camera_quantization_scheme="mu_law",
        ),
        num_empty_frames=5,
        callbacks=[commands, telemetry],
    )
    # MineRL clears its seed after reset. Reapply it before every episode.
    seed, inner, original_reset = env.seed, env.env, env.reset

    def reset_with_pinned_seed(*args, **kwargs):
        inner.seed(seed, seed_spaces=False)
        return original_reset(*args, **kwargs)

    env.reset = reset_with_pinned_seed
    return env

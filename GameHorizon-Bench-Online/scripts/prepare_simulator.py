#!/usr/bin/env python3
"""Prepare the externally installed MineStudio engine and display-aware launcher."""

from pathlib import Path
import platform
from importlib import metadata
import os

ORIGINAL = """    else
        xvfb-run -a java -Xmx$maxMem -jar $fatjar --envPort=$port
    fi
else
"""
REPLACEMENT = """    else
        # GameHorizon Online: reuse the assigned X display.
        if [ -n "${DISPLAY:-}" ]; then
            java -Xmx$maxMem -jar $fatjar --envPort=$port
        else
            xvfb-run -a java -Xmx$maxMem -jar $fatjar --envPort=$port
        fi
    fi
else
"""


def main():
    if platform.system() != "Linux":
        raise SystemExit("Prepare the MineStudio runtime on Linux")
    if metadata.version("minestudio") != "1.1.6":
        raise SystemExit("This setup helper targets MineStudio 1.1.6")
    if not os.environ.get("MINESTUDIO_DIR"):
        raise SystemExit(
            "Set MINESTUDIO_DIR to the engine/cache directory before setup"
        )
    import minestudio
    from minestudio.simulator.entry import download_engine

    launcher = Path(minestudio.__file__).parent / "simulator/minerl/env/launchClient.sh"
    text = launcher.read_text(encoding="utf-8")
    if REPLACEMENT not in text and "# MCU R6: reuse the assigned X display." not in text:
        if ORIGINAL not in text:
            raise SystemExit(
                f"Unexpected MineStudio launcher; no changes made: {launcher}"
            )
        launcher.write_text(text.replace(ORIGINAL, REPLACEMENT, 1), encoding="utf-8")
    engine = (
        Path(os.environ["MINESTUDIO_DIR"]).expanduser()
        / "engine/build/libs/mcprec-6.13.jar"
    )
    if not engine.is_file():
        download_engine()
    if not engine.is_file():
        raise SystemExit(f"Engine was not found after downloading: {engine}")
    print(f"Simulator prepared: {engine}")


if __name__ == "__main__":
    main()

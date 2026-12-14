"""Canonical game names and dataset paths for the multi-game 3A benchmark.

The corpus uses three slightly different naming styles that must be reconciled:
  * annotation game folder (lower_snake): eldenring, roco_kingdom_world, ...
  * video game folder (CamelCase):        EldenRing, RocoKingdomWorld, ...
  * keybind filename:                      EldenRing_keybinds.json, ...

We treat the annotation game folder name as the canonical key everywhere and map
out to the video folder / keybind file through the tables below.
"""
from __future__ import annotations

import os
from pathlib import Path

def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


# Roots for rebuilding items. Evaluation does not need these: it only needs
# --video-root pointed at a download of GameHorizon-Bench-Offline.
ANNOTATION_ROOT = _env_path("GAMEHORIZON_ANNOTATION_ROOT")
VIDEO_ROOT = _env_path("GAMEHORIZON_VIDEO_ROOT")
KEYBIND_DIR = _env_path("GAMEHORIZON_KEYBIND_DIR")
MERGED_INDEX = (ANNOTATION_ROOT / "merged_index.json") if ANNOTATION_ROOT else None

# canonical (annotation) game -> video folder name
GAME_TO_VIDEO = {
    "apex_legends": "ApexLegends",
    "cyberpunk_2077": "Cyberpunk2077",
    "eldenring": "EldenRing",
    "eldenring_nightreign": "EldenRing_NightReign",
    "gta5": "GTA5",
    "minecraft": "Minecraft",
    "roco_kingdom_world": "RocoKingdomWorld",
    "the_witcher3": "TheWitcher3",
    "watch_dogs2": "WatchDogs",
    "wuthering_waves": "WutheringWaves",
}

# canonical (annotation) game -> keybind filename
GAME_TO_KEYBIND = {
    "apex_legends": "Apex_Legends_keybinds.json",
    "cyberpunk_2077": "Cyberpunk_2077_keybinds.json",
    "eldenring": "EldenRing_keybinds.json",
    "eldenring_nightreign": "EldenRing_NightReign_keybinds.json",
    "gta5": "GTA5_keybinds.json",
    "minecraft": "Minecraft_keybinds.json",
    "roco_kingdom_world": "RocoKingdomWorld_keybinds.json",
    "the_witcher3": "TheWitcher3_keybinds.json",
    "watch_dogs2": "WatchDogs2_keybinds.json",
    "wuthering_waves": "WutheringWaves_keybinds.json",
}

# human-facing display name used inside question text (game: ...)
GAME_DISPLAY = {
    "apex_legends": "Apex Legends",
    "cyberpunk_2077": "Cyberpunk 2077",
    "eldenring": "Elden Ring",
    "eldenring_nightreign": "Elden Ring Nightreign",
    "gta5": "GTA V",
    "minecraft": "Minecraft",
    "roco_kingdom_world": "Roco Kingdom World",
    "the_witcher3": "The Witcher 3",
    "watch_dogs2": "Watch Dogs 2",
    "wuthering_waves": "Wuthering Waves",
}

GAMES = list(GAME_TO_VIDEO.keys())

# Per-game camera-motion thresholds, calibrated on the corpus (data_stats/
# mouse_calibration.py): deadzone = max(8, round(per-frame p70)); phase_min =
# round(per-frame p90). Mouse sensitivity varies ~10x across games, so a single
# global threshold would over/under-trigger camera tokens.
CAMERA_CONFIG = {
    #                      deadzone  phase_min
    "apex_legends":         {"deadzone": 22, "phase_min": 71},
    "cyberpunk_2077":       {"deadzone": 17, "phase_min": 88},
    "eldenring":            {"deadzone": 15, "phase_min": 77},
    "eldenring_nightreign": {"deadzone": 76, "phase_min": 510},
    "gta5":                 {"deadzone": 8,  "phase_min": 59},
    "minecraft":            {"deadzone": 19, "phase_min": 77},
    "roco_kingdom_world":   {"deadzone": 8,  "phase_min": 21},
    "the_witcher3":         {"deadzone": 13, "phase_min": 60},
    "watch_dogs2":          {"deadzone": 8,  "phase_min": 10},
    "wuthering_waves":      {"deadzone": 8,  "phase_min": 50},
}

# fallback for unknown games (overall p70 / p90)
CAMERA_DEFAULT = {"deadzone": 14, "phase_min": 78}


def camera_config(game: str) -> dict:
    return CAMERA_CONFIG.get(game, CAMERA_DEFAULT)


# Layout of keybinds/ in TencentARC/GameHorizon-Data: <dir>/<file>.
GAME_TO_HF_KEYBIND = {
    "apex_legends": "apex_legends/Apex_Legends_keybinds.json",
    "cyberpunk_2077": "cyberpunk_2077/Cyberpunk_2077_keybinds.json",
    "eldenring": "eldenring/EldenRing_keybinds.json",
    "eldenring_nightreign": "eldenring_nightreign/EldenRing_NightReign_keybinds.json",
    "gta5": "gta5/GTA5_keybinds.json",
    "minecraft": "minecraft/Minecraft_keybinds.json",
    "roco_kingdom_world": "roco_kingdom_world/Roco_Kingdom_World_keybinds.json",
    "the_witcher3": "the_witcher_3/The_Witcher_3_keybinds.json",
    "watch_dogs2": "watch_dogs_2/Watch_Dogs_2_keybinds.json",
    "wuthering_waves": "wuthering_waves/Wuthering_Waves_keybinds.json",
}


def keybind_path(game: str, keybind_dir: Path | str | None = None) -> Path:
    d = Path(keybind_dir) if keybind_dir else KEYBIND_DIR
    if d is None:
        raise ValueError("Set GAMEHORIZON_KEYBIND_DIR to the keybind directory.")
    for rel in (GAME_TO_HF_KEYBIND.get(game), GAME_TO_KEYBIND[game]):
        if rel and (d / rel).is_file():
            return d / rel
    raise FileNotFoundError(f"no keybind file for {game} under {d}")


def display_name(game: str) -> str:
    return GAME_DISPLAY.get(game, game)

#!/usr/bin/env python3
"""Reject task-specific hints from a generic full-task system prompt."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FORBIDDEN_LITERALS = (
    "audited",
    "straight ahead",
    "bucket",
    "lava",
    "golden sword",
    "spider",
    "oak fence",
    "animal pen",
    "wooden axe",
    "item frame",
    "armor stand",
    "chest",
    "shear",
    "sheep",
    "wool",
    "oak planks",
    "oak log",
    "sticks",
    "leather",
    "smooth stone",
    "furnace",
    "ins_plan_test_0184",
    "ins_plan_causal_golden_sword_spider",
    "ins_plan_test_1549",
    "ins_plan_causal_craft_item_frame",
    "ins_plan_test_2140",
    "ins_plan_causal_craft_armor_stand",
    "ins_plan_causal_shear_store",
)
FORBIDDEN_INSTRUCTION_FRAGMENTS = (
    "collect lava using",
    "select the golden sword",
    "repair the gap",
    "craft an item frame",
    "craft a wooden axe",
    "craft an armor stand",
    "retrieve shears",
    "chop down trees",
    "store the wool",
)
FORBIDDEN_PATTERNS = {
    "imperative exact hotbar slot": re.compile(
        r"\b(?:press|choose|select|use|switch to)\s+(?:the\s+)?hotbar\.[1-9]\b",
        re.IGNORECASE,
    ),
    "hotbar content mapping": re.compile(
        r"\bhotbar\.[1-9]\b.{0,60}\b(?:contains|holds|has|for)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "world coordinate tuple": re.compile(
        r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*," r"\s*-?\d+(?:\.\d+)?\s*\)"
    ),
    "named coordinate assignment": re.compile(
        r"\b(?:chest|gap|sheep|target|player)\s*=", re.IGNORECASE
    ),
    "axis coordinate assignment": re.compile(
        r"\b[xyz]\s*=\s*-?\d+(?:\.\d+)?\b", re.IGNORECASE
    ),
    "fixed initial direction": re.compile(
        r"\b(?:starts?|begins?|initially|spawns?)\b.{0,80}"
        r"\b(?:ahead|behind|left|right|north|south|east|west)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "direct layout anchor": re.compile(
        r"\b(?:directly|immediately)\s+(?:ahead|behind|left|right|north|south|east|west)\b",
        re.IGNORECASE,
    ),
}
REQUIRED_LITERALS = (
    "persistent episode ledger",
    "there is no world reset between stages",
    "hotbar.1 .. hotbar.9",
    "automatically followed by one neutral release frame",
    "stop any previous-stage action pattern",
    "For crafting, prefer the recipe book",
)


def audit_prompt(text: str) -> dict[str, object]:
    lowered = text.lower()
    normalized = " ".join(lowered.split())
    failures = [
        f"forbidden task-specific literal: {literal}"
        for literal in FORBIDDEN_LITERALS
        if literal in normalized
    ]
    failures.extend(
        f"forbidden task instruction fragment: {fragment}"
        for fragment in FORBIDDEN_INSTRUCTION_FRAGMENTS
        if fragment in normalized
    )
    failures.extend(
        f"forbidden {label}: {match.group(0)}"
        for label, pattern in FORBIDDEN_PATTERNS.items()
        if (match := pattern.search(text)) is not None
    )
    failures.extend(
        f"missing generic invariant: {literal}"
        for literal in REQUIRED_LITERALS
        if literal.lower() not in normalized
    )
    return {
        "schema_version": 1,
        "task_independent": not failures,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = {"prompt": str(args.prompt), **audit_prompt(args.prompt.read_text())}
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 1 if args.strict and report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

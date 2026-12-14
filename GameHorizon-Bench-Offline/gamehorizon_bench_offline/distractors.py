"""LLM distractor generation, adapted to be per-game.

Same method as the old benchmark — minimal single-object/action perturbations
that stay fluent and internally consistent — but the game name is injected and
the Minecraft-specific examples are replaced with game-agnostic guidance so
distractors match each game's own objects/enemies/weapons/locations.

Distractor roles by task (see tasks/*):
  * Task1 / Task2: real same-scene sequences first; these fns only FILL shortfalls.
  * Task3: these fns are the PRIMARY mechanism (coherent Mid|Fine[|Actions] bundles).

Any client exposing ``complete(prompt: str, images: list) -> str`` works.
"""
from __future__ import annotations

import re
from typing import Callable, List, Sequence

from gamehorizon_bench_offline.games import display_name
from gamehorizon_bench_offline.schema import InstructionLevel

# Game-agnostic guidance shared by every prompt. {game} is the display name.
_CHANGE_RULE = (
    "- Make the SMALLEST possible change: alter EXACTLY ONE object / target /"
    " enemy / weapon / item / location / action, and keep EVERY OTHER WORD"
    " identical to the correct text.\n"
    "- The changed word must be a plausible in-game alternative that actually"
    " exists in {game} (swap it for another object/target/enemy/weapon/location"
    " that fits this game's world), so the sentence stays fluent and realistic"
    " but its meaning is now WRONG.\n"
    "- Each alternative must differ from the correct one (and from the others) in"
    " a DIFFERENT single spot.\n"
    "- Do NOT reorder, add, or remove clauses; do NOT paraphrase the whole"
    " sentence; change only that one word/phrase.\n"
)

_PERTURB_PROMPT = (
    "You are creating HARD distractor options for a multiple-choice question"
    " about a {game} player's instruction/goal.\n"
    "Given the CORRECT instruction below, write {n} ALTERNATIVE instructions.\n"
    "Rules (make them HARD, minimally different):\n"
    + _CHANGE_RULE +
    "CORRECT instruction:\n\"{correct}\"\n\n"
    "Output exactly {n} alternatives, one per line, no numbering, no quotes, no"
    " extra text."
)

_PAIR_PROMPT = (
    "You are creating HARD distractors for a multiple-choice question about a"
    " {game} player's goal hierarchy.\n"
    "Each option lists goals at two levels in EXACTLY this format:\n"
    "Mid: <mid-level goal> | Fine: <fine-grained goal>\n"
    "Given the CORRECT hierarchy below, write {n} ALTERNATIVE hierarchies that:\n"
    "- are INTERNALLY CONSISTENT: the Mid and Fine must agree (Fine plausibly"
    " serves Mid); NO contradiction;\n"
    "- change only ONE object/target/enemy/weapon/location and propagate that"
    " SAME change consistently across both levels; keep the same setting/context"
    " so the alternative stays visually plausible for {game};\n"
    "- differ from the correct one and from each other only in that subtle way;\n"
    "- use EXACTLY the same 'Mid: ... | Fine: ...' format.\n"
    "CORRECT:\n{correct}\n\n"
    "Output exactly {n} lines, one alternative per line, no numbering, no extra text."
)

_PAIR_BUNDLE_PROMPT = (
    "You are creating HARD distractors for a multiple-choice question about a"
    " {game} player's goals AND actions.\n"
    "Each option has THREE fields in EXACTLY this format:\n"
    "Mid: <mid-level goal> | Fine: <fine-grained goal> | Actions: <short ordered"
    " key/mouse action summary>\n"
    "Given the CORRECT bundle below, write {n} ALTERNATIVE bundles that:\n"
    "- are INTERNALLY CONSISTENT: the Mid, Fine AND Actions must all agree (the"
    " actions must plausibly achieve that fine goal, which serves that mid goal);"
    " NO contradiction;\n"
    "- change only ONE object/target/enemy/weapon/location and propagate it"
    " consistently across all three fields; keep the same setting/context so it"
    " stays visually plausible for {game};\n"
    "- differ from the correct one and from each other only in that subtle way;\n"
    "- use EXACTLY the same 'Mid: ... | Fine: ... | Actions: ...' format.\n"
    "CORRECT:\n{correct}\n\n"
    "Output exactly {n} lines, one alternative per line, no numbering or extra text."
)


def _clean_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^\s*(?:\d+[\).:]|[-*•])\s*", "", line)
    return line.strip().strip('"').strip()


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def make_perturbation_fn(
    client, game: str
) -> Callable[[InstructionLevel, str, Sequence[str], int], List[str]]:
    """fn(level, correct, existing, n) -> n fluent, meaning-changed variants of a
    single instruction, using game-appropriate object swaps."""
    game_disp = display_name(game)

    def perturb(level: InstructionLevel, correct: str, existing: Sequence[str], n: int) -> List[str]:
        prompt = _PERTURB_PROMPT.format(n=n, correct=correct, game=game_disp)
        try:
            raw = client.complete(prompt, [])
        except Exception:  # noqa: BLE001
            return []
        banned = {_norm(correct)} | {_norm(e) for e in existing}
        out: List[str] = []
        for line in raw.splitlines():
            cand = _clean_line(line)
            if cand and _norm(cand) not in banned:
                banned.add(_norm(cand))
                out.append(cand)
        return out[:n]

    return perturb


def make_pair_fn(client, game: str) -> Callable[[str, int], List[str]]:
    """fn(correct_rendered, n) -> n internally-consistent Mid|Fine hierarchies
    (Task3 no-action variant)."""
    game_disp = display_name(game)

    def gen(correct_rendered: str, n: int) -> List[str]:
        prompt = _PAIR_PROMPT.format(n=n, correct=correct_rendered, game=game_disp)
        try:
            raw = client.complete(prompt, [])
        except Exception:  # noqa: BLE001
            return []
        banned = {_norm(correct_rendered)}
        out: List[str] = []
        for line in raw.splitlines():
            cand = _clean_line(line)
            if "mid:" in cand.lower() and "fine:" in cand.lower() and _norm(cand) not in banned:
                banned.add(_norm(cand))
                out.append(cand)
        return out[:n]

    return gen


def make_pair_bundle_fn(client, game: str) -> Callable[[str, int], List[str]]:
    """fn(correct_rendered, n) -> n internally-consistent Mid|Fine|Actions
    bundles (Task3 main, with actions)."""
    game_disp = display_name(game)

    def gen(correct_rendered: str, n: int) -> List[str]:
        prompt = _PAIR_BUNDLE_PROMPT.format(n=n, correct=correct_rendered, game=game_disp)
        try:
            raw = client.complete(prompt, [])
        except Exception:  # noqa: BLE001
            return []
        banned = {_norm(correct_rendered)}
        out: List[str] = []
        for line in raw.splitlines():
            cand = _clean_line(line)
            if "mid:" in cand.lower() and "actions:" in cand.lower() and _norm(cand) not in banned:
                banned.add(_norm(cand))
                out.append(cand)
        return out[:n]

    return gen

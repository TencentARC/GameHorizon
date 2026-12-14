"""Task3 — multi-level consistency (Mid/Fine [+ Actions]).

This is the old T4. For each (L2 mid, L1 fine) anchor, the correct option is the
true hierarchy — with_action=True (MAIN) appends the ground-truth compact action
sequence; with_action=False (variant B) is goals only. The 3 distractors are
COHERENT alternative bundles from a per-game LLM fn (single-object change
propagated across all fields), so there is no single-level-contradiction shortcut
and the model must ground on the clip.
"""
from __future__ import annotations

import random
from typing import Callable, List, Optional

from gamehorizon_bench_offline.actions import (
    camera_thresholds,
    compact_action_sequence,
    decode_action_states,
    load_keybinds,
    segment_action_phases,
)
from gamehorizon_bench_offline.games import display_name
from gamehorizon_bench_offline.schema import Scene
from gamehorizon_bench_offline.segment import build_hierarchy
from gamehorizon_bench_offline.tasks.base import BenchItem, frame_source_for

TASK_NAME = "T3_consistency"

_QUESTION_PAIR = (
    "The images are frames sampled in order from a gameplay clip (game: {game})."
    " Each option describes the player's goals at two levels of abstraction"
    " (Mid / Fine). Every option is internally consistent, but only one actually"
    " matches this clip. Which hierarchy is correct for the clip?"
)
_QUESTION_PAIR_ACT = (
    "The images are frames sampled in order from a gameplay clip (game: {game})."
    " Each option describes the player's goals at two levels (Mid / Fine) AND the"
    " key/mouse actions taken. Every option is internally consistent, but only one"
    " matches this clip. Which one is correct?"
)


def _render_pair(l2: str, l1: str) -> str:
    return f"Mid: {l2} | Fine: {l1}"


def _render_pair_bundle(l2: str, l1: str, actions: str) -> str:
    return f"Mid: {l2} | Fine: {l1} | Actions: {actions}"


def build_t3_consistency_items(
    scene: Scene,
    rng: Optional[random.Random] = None,
    max_items: Optional[int] = None,
    with_action: bool = True,
    pair_fn: Optional[Callable[[str, int], List[str]]] = None,
    pair_bundle_fn: Optional[Callable[[str, int], List[str]]] = None,
) -> List[BenchItem]:
    """Build Task3 consistency items (Mid/Fine [+Actions]).

    with_action=True uses pair_bundle_fn (MAIN); with_action=False uses pair_fn
    (variant B). The chosen distractor fn must be supplied (per-game LLM)."""
    rng = rng or random.Random()
    h = build_hierarchy(scene)
    dfn = pair_bundle_fn if with_action else pair_fn
    if dfn is None:
        raise ValueError(f"missing distractor fn for Task3 (with_action={with_action})")

    if with_action:
        keybinds = load_keybinds(scene.game)
        states = decode_action_states(scene)
        deadzone, phase_min = camera_thresholds(scene.game)

    anchors = [(r2, r1) for r2 in h.l2 for r1 in r2.children]
    items: List[BenchItem] = []
    made = 0
    for r2, r1 in anchors:
        if not (r2.instruction and r1.instruction):
            continue

        if with_action:
            action_seq = compact_action_sequence(
                segment_action_phases(states[r1.start_pos: r1.end_pos + 1], keybinds,
                                      scene.fps, deadzone=deadzone),
                camera_min=phase_min, deadzone=deadzone,
            )
            correct = _render_pair_bundle(r2.instruction, r1.instruction, action_seq)
            question = _QUESTION_PAIR_ACT.format(game=display_name(scene.game))
        else:
            correct = _render_pair(r2.instruction, r1.instruction)
            question = _QUESTION_PAIR.format(game=display_name(scene.game))

        alts = dfn(correct, 3)
        if len(alts) < 3:
            continue

        options = [correct, *alts[:3]]
        order = list(range(4))
        rng.shuffle(order)
        shuffled = [options[i] for i in order]
        answer_index = order.index(0)

        items.append(BenchItem(
            task=TASK_NAME,
            level="hierarchy",
            game=scene.game,
            scene_name=scene.scene_name,
            question=question,
            options=shuffled,
            answer_index=answer_index,
            frame_sources=[frame_source_for(scene, r1.start_pos, r1.end_pos)],
            meta={
                "l1_seg": [round(r1.start_s, 2), round(r1.end_s, 2)],
                "with_action": with_action,
                "distractor_style": "coherent_pair_bundle" if with_action else "coherent_pair",
                "levels": ["level_2", "level_1"],
            },
        ))
        made += 1
        if max_items and made >= max_items:
            break
    return items

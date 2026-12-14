"""Task2 variant B — bottom-up abstraction (summary): L1 sub-goals -> pick L2 goal.

This is the old T2. Given a parent L2 segment's frames plus the ordered list of
its L1 child sub-goals, the correct answer is the parent L2 goal. Distractors are
same-game L2 goals (length-matched) with per-game LLM perturbation as fallback.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Sequence

from gamehorizon_bench_offline.games import display_name
from gamehorizon_bench_offline.schema import InstructionLevel, Scene
from gamehorizon_bench_offline.segment import build_hierarchy
from gamehorizon_bench_offline.tasks.base import (
    BenchItem,
    build_mcq,
    frame_source_for,
    length_matched_distractors,
)

TASK_NAME = "T2_abstraction"

_QUESTION = (
    "The images are frames sampled in order from a gameplay clip (game: {game})."
    " During this clip the player pursued the following lower-level sub-goals, in"
    " order:\n{subgoals}\nWhich option best describes the player's single"
    " higher-level goal that these sub-goals collectively serve?"
)


def _take_uniform(items, k):
    """Uniformly sample k items, preserving order (k<=0 -> [], k>=N -> all)."""
    n = len(items)
    if k <= 0:
        return []
    if k >= n:
        return list(items)
    idxs = [round(i * (n - 1) / (k - 1)) if k > 1 else 0 for i in range(k)]
    seen, out = set(), []
    for j in idxs:
        if j not in seen:
            seen.add(j)
            out.append(items[j])
    return out


def _dedup_ordered(texts: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for t in texts:
        if t not in seen and t not in (None, ""):
            seen.add(t)
            out.append(t)
    return out


def _word_len(text: str) -> int:
    return len(text.split())


def collect_instruction_pool(scenes: Sequence[Scene], level: InstructionLevel) -> List[str]:
    """Distinct instruction texts of a level across scenes (for a same-game pool)."""
    seen = set()
    pool: List[str] = []
    for scene in scenes:
        for text in scene.distinct_instructions(level):
            if text not in seen:
                seen.add(text)
                pool.append(text)
    return pool


def build_t2_abstraction_items(
    scene: Scene,
    num_options: int = 4,
    rng: Optional[random.Random] = None,
    max_subgoals: int = 8,
    distractor_pool: Optional[List[str]] = None,  # same-game L2 goals
    distractor_fn: Optional[
        Callable[[InstructionLevel, str, Sequence[str], int], List[str]]
    ] = None,
) -> List[BenchItem]:
    rng = rng or random.Random()
    hierarchy = build_hierarchy(scene)
    items: List[BenchItem] = []

    for parent in hierarchy.l2:
        if not parent.children:
            continue
        correct = parent.instruction
        all_subgoals = _dedup_ordered([c.instruction for c in parent.children])
        if not correct or not all_subgoals:
            continue
        subgoals = _take_uniform(all_subgoals, min(max_subgoals, len(all_subgoals)))

        distractors: List[str] = []
        if distractor_pool:
            distractors = length_matched_distractors(
                distractor_pool, correct, num_options - 1, rng, _word_len
            )
        generated: List[str] = []
        if len(distractors) < num_options - 1 and distractor_fn is not None:
            need = num_options - 1 - len(distractors)
            generated = distractor_fn(InstructionLevel.L2, correct, [correct, *distractors], need)
            distractors = [*distractors, *generated][: num_options - 1]
        if len(distractors) < num_options - 1:
            continue

        options, answer_index = build_mcq(correct, distractors, rng)
        subgoal_text = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(subgoals))
        question = _QUESTION.format(game=display_name(scene.game), subgoals=subgoal_text)
        items.append(BenchItem(
            task=TASK_NAME,
            level=InstructionLevel.L2.value,
            game=scene.game,
            scene_name=scene.scene_name,
            question=question,
            options=options,
            answer_index=answer_index,
            frame_sources=[frame_source_for(scene, parent.start_pos, parent.end_pos)],
            meta={
                "direction": "L1->L2",
                "num_subgoals_shown": len(subgoals),
                "num_subgoals_total": len(all_subgoals),
                "parent_seg": [round(parent.start_s, 2), round(parent.end_s, 2)],
                "generated_options": generated,
            },
        ))
    return items

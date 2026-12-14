"""Task2 main + variant A — top-down decomposition: L2 goal -> ordered L1 sub-goals.

This is the old T3 and the Task2 MAIN line. Given a parent L2 segment's frames +
its high-level goal, the correct answer is the correct ORDERED sub-goal sequence
(its L1 children). Distractors mix wrong orderings (shuffles, tests sequencing)
with other same-scene parents' sequences (tests content); per-game LLM
perturbation fills shortfalls.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Sequence

from gamehorizon_bench_offline.games import display_name
from gamehorizon_bench_offline.schema import InstructionLevel, Scene
from gamehorizon_bench_offline.segment import build_hierarchy
from gamehorizon_bench_offline.tasks.base import BenchItem, build_mcq, frame_source_for
from gamehorizon_bench_offline.tasks.t2_abstraction import _dedup_ordered, _take_uniform

TASK_NAME = "T2_decomposition"

_QUESTION = (
    "The images are frames sampled in order from a gameplay clip (game: {game})."
    " The player's high-level goal is: \"{instruction}\".\n"
    "Which option lists the correct ordered sequence of lower-level sub-goals the"
    " player actually followed to achieve it?"
)


def _render_seq(steps: Sequence[str]) -> str:
    return " -> ".join(steps)


def _distinct_shuffles(steps: List[str], rng: random.Random, count: int) -> List[str]:
    """Up to `count` distinct re-orderings of steps that differ from the original."""
    out: List[str] = []
    seen = {tuple(steps)}
    tries = 0
    limit = max(count * 30, 30)
    while len(out) < count and tries < limit:
        perm = steps[:]
        rng.shuffle(perm)
        t = tuple(perm)
        if t not in seen:
            seen.add(t)
            out.append(_render_seq(perm))
        tries += 1
    return out


def build_t2_decomposition_items(
    scene: Scene,
    num_options: int = 4,
    rng: Optional[random.Random] = None,
    max_steps: int = 5,
    distractor_pool: Optional[List[str]] = None,  # same-game rendered sub-goal seqs
    distractor_fn: Optional[
        Callable[[InstructionLevel, str, Sequence[str], int], List[str]]
    ] = None,
) -> List[BenchItem]:
    rng = rng or random.Random()
    hierarchy = build_hierarchy(scene)
    parents = hierarchy.l2
    items: List[BenchItem] = []

    seqs: Dict[int, List[str]] = {}
    for p in parents:
        subs = _dedup_ordered([c.instruction for c in p.children])
        seqs[id(p)] = _take_uniform(subs, min(max_steps, len(subs)))

    for p in parents:
        steps = seqs[id(p)]
        # need >=3 steps so there are >=(num_options-1) distinct re-orderings; this
        # makes a pure TEMPORAL-ORDERING question (all options share the same
        # sub-goals, differ only in order) that requires watching the video —
        # matching the old T3 difficulty (content-only distractors were text-solvable).
        if len(steps) < 3:
            continue
        correct = _render_seq(steps)

        # SHUFFLES FIRST: distractors are re-orderings of the SAME steps.
        shuffles = _distinct_shuffles(steps, rng, num_options - 1)
        candidates: List[str] = list(shuffles)
        # top up only if a short sequence can't yield enough distinct orderings
        if len(candidates) < num_options - 1:
            seen = {correct, *candidates}
            content = [_render_seq(seqs[id(q)]) for q in parents
                       if q is not p and len(seqs[id(q)]) >= 2]
            if distractor_pool:
                content += list(distractor_pool)
            for c in content:
                if c not in seen:
                    seen.add(c)
                    candidates.append(c)
                if len(candidates) >= num_options - 1:
                    break
        distractors = candidates[: num_options - 1]

        generated: List[str] = []
        if len(distractors) < num_options - 1 and distractor_fn is not None:
            need = num_options - 1 - len(distractors)
            generated = distractor_fn(InstructionLevel.L2, correct, [correct, *distractors], need)
            distractors = [*distractors, *generated][: num_options - 1]
        if len(distractors) < num_options - 1:
            continue

        options, answer_index = build_mcq(correct, distractors, rng)
        items.append(BenchItem(
            task=TASK_NAME,
            level=InstructionLevel.L2.value,
            game=scene.game,
            scene_name=scene.scene_name,
            question=_QUESTION.format(game=display_name(scene.game), instruction=p.instruction),
            options=options,
            answer_index=answer_index,
            frame_sources=[frame_source_for(scene, p.start_pos, p.end_pos)],
            meta={
                "direction": "L2->L1",
                "num_steps": len(steps),
                "num_children_total": len(p.children),
                "parent_seg": [round(p.start_s, 2), round(p.end_s, 2)],
                "generated_options": generated,
            },
        ))
    return items

"""Task1 — temporal action recognition / prediction (L1), the A-G variant grid.

A scene's L1 segments each have an ordered ground-truth action sequence
(compact_action_sequence). For each segment we build a 4-way MCQ whose correct
answer is that sequence; distractors are length-matched real action sequences
from temporally-distant segments of the SAME scene (same game), with LLM
perturbation only as a shortfall fill.

The variant grid = {prediction target} x {instruction provided}:
              target=CURRENT (perception)   target=NEXT (planning)
  no instr        B                             A (== E)
  L1 (short)      C  (== main line)             F
  L1+L2           D                             G
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Sequence

from gamehorizon_bench_offline.actions import (
    ActionState,
    camera_thresholds,
    compact_action_sequence,
    decode_action_states,
    load_keybinds,
    segment_action_phases,
)
from gamehorizon_bench_offline.games import display_name
from gamehorizon_bench_offline.schema import InstructionLevel, Scene
from gamehorizon_bench_offline.segment import InstructionSegment, build_hierarchy, segment_by_level
from gamehorizon_bench_offline.tasks.base import (
    BenchItem,
    build_mcq,
    frame_source_for,
    length_matched_distractors,
)

TASK_NAME = "T1_temporal"

CONFIG_FRAMES = "frames"                       # frames only
CONFIG_FRAMES_INSTR = "frames_instruction"     # + current L1 instruction
CONFIG_FRAMES_INSTR_L1L2 = "frames_instruction_l1l2"  # + current L1 and its L2 parent
CONFIG_FRAMES_NEXT_INSTR = "frames_next_instruction"  # + the NEXT (answer) L1 instruction

TARGET_CURRENT = "current"
TARGET_NEXT = "next"

# variant letter -> (input_config, target)
VARIANT_GRID = {
    "A": (CONFIG_FRAMES, TARGET_NEXT),
    "B": (CONFIG_FRAMES, TARGET_CURRENT),
    "C": (CONFIG_FRAMES_INSTR, TARGET_CURRENT),          # main line
    "D": (CONFIG_FRAMES_INSTR_L1L2, TARGET_CURRENT),
    "E": (CONFIG_FRAMES, TARGET_NEXT),                   # identical to A
    "F": (CONFIG_FRAMES_INSTR, TARGET_NEXT),
    "G": (CONFIG_FRAMES_INSTR_L1L2, TARGET_NEXT),
}
MAIN_VARIANT = "C"

_PREFIX = {
    CONFIG_FRAMES: (
        "The images are frames sampled in order from a gameplay clip (game: {game})."
    ),
    CONFIG_FRAMES_INSTR: (
        "The images are frames sampled in order from a gameplay clip (game: {game})."
        " The player's current instruction is: \"{l1}\"."
    ),
    CONFIG_FRAMES_INSTR_L1L2: (
        "The images are frames sampled in order from a gameplay clip (game: {game})."
        " The player's higher-level goal is: \"{l2}\". Within that goal, the"
        " player's current instruction is: \"{l1}\"."
    ),
    CONFIG_FRAMES_NEXT_INSTR: (
        "The images are frames sampled in order from a gameplay clip (game: {game})."
        " The player's NEXT instruction (the goal they are about to pursue) is:"
        " \"{l1}\"."
    ),
}

_TAIL = {
    TARGET_CURRENT: " Which option best describes the sequence of actions the player is performing IN these frames?",
    TARGET_NEXT: " Which option best describes the sequence of actions the player performs NEXT (after these frames)?",
}


def _seq_len(text: str) -> int:
    return text.count(" -> ") + 1


def _l1_action_seq(
    seg: InstructionSegment, states: Sequence[ActionState],
    keybinds: Dict[str, str], fps: float, deadzone: float, phase_min: float,
) -> Optional[str]:
    phases = segment_action_phases(states[seg.start_pos: seg.end_pos + 1], keybinds, fps,
                                   deadzone=deadzone)
    seq = compact_action_sequence(phases, camera_min=phase_min, deadzone=deadzone)
    return seq


def _l2_parent_of(l1seg: InstructionSegment, l2segs: Sequence[InstructionSegment]) -> Optional[str]:
    best, best_ov = None, 0
    for p in l2segs:
        ov = p.overlap(l1seg)
        if ov > best_ov:
            best_ov, best = ov, p
    return best.instruction if best else None


def build_t1_items(
    scene: Scene,
    input_config: str = CONFIG_FRAMES_INSTR,
    target: str = TARGET_CURRENT,
    num_options: int = 4,
    rng: Optional[random.Random] = None,
    min_frames: int = 8,
    min_gap: int = 3,
    max_items: Optional[int] = None,
    distractor_fn: Optional[
        Callable[[InstructionLevel, str, Sequence[str], int], List[str]]
    ] = None,
) -> List[BenchItem]:
    """Build Task1 (L1 action) MCQ items for one (input_config, target) config."""
    rng = rng or random.Random()
    keybinds = load_keybinds(scene.game)
    states = decode_action_states(scene)
    deadzone, phase_min = camera_thresholds(scene.game)
    game_disp = display_name(scene.game)

    segs = segment_by_level(scene, InstructionLevel.L1)
    if len(segs) < 2:
        return []
    l2segs = build_hierarchy(scene).l2 if input_config == CONFIG_FRAMES_INSTR_L1L2 else []

    # precompute action sequences per segment
    seqs = [
        _l1_action_seq(s, states, keybinds, scene.fps, deadzone, phase_min) for s in segs
    ]

    items: List[BenchItem] = []
    made = 0
    n_iter = len(segs) - 1 if target == TARGET_NEXT else len(segs)
    for i in range(n_iter):
        cur = segs[i]
        ans_idx = i + 1 if target == TARGET_NEXT else i
        ans_seg = segs[ans_idx]
        if cur.num_frames < min_frames:
            continue
        correct = seqs[ans_idx]
        if not correct or correct == "No action (idle)":
            continue

        far = [j for j in range(len(segs)) if abs(j - ans_idx) > min_gap]
        pool = [seqs[j] for j in far if seqs[j] and seqs[j] != "No action (idle)"]
        distractors = length_matched_distractors(pool, correct, num_options - 1, rng, _seq_len)
        max_len_gap = max((abs(_seq_len(d) - _seq_len(correct)) for d in distractors), default=0)

        generated: List[str] = []
        if len(distractors) < num_options - 1 and distractor_fn is not None:
            need = num_options - 1 - len(distractors)
            generated = distractor_fn(InstructionLevel.L1, correct, [correct, *distractors], need)
            distractors = [*distractors, *generated][: num_options - 1]
        if len(distractors) < num_options - 1:
            continue

        options, answer_index = build_mcq(correct, distractors, rng)
        l1_text = ans_seg.instruction if input_config == CONFIG_FRAMES_NEXT_INSTR else cur.instruction
        l2_text = _l2_parent_of(cur, l2segs) if input_config == CONFIG_FRAMES_INSTR_L1L2 else None
        prefix = _PREFIX[input_config].format(game=game_disp, l1=l1_text, l2=l2_text)
        question = prefix + _TAIL[target]

        items.append(BenchItem(
            task=TASK_NAME,
            level=InstructionLevel.L1.value,
            game=scene.game,
            scene_name=scene.scene_name,
            question=question,
            options=options,
            answer_index=answer_index,
            frame_sources=[frame_source_for(scene, cur.start_pos, cur.end_pos)],
            meta={
                "input_config": input_config,
                "target": target,
                "cur_instruction": cur.instruction,
                "cur_seg": [round(cur.start_s, 2), round(cur.end_s, 2)],
                "answer_seg": [round(ans_seg.start_s, 2), round(ans_seg.end_s, 2)],
                "max_len_gap": max_len_gap,
                "generated_options": generated,
            },
        ))
        made += 1
        if max_items and made >= max_items:
            break
    return items

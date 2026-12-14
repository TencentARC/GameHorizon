"""Pair the instruction hierarchy with the player's ground-truth actions.

Two-level (L2 -> L1). Each node carries a cumulative action summary; L1 nodes
additionally carry the ordered action phases (the "means" of the fine goal).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from gamehorizon_bench_offline.actions import (
    ActionPhase,
    ActionState,
    camera_thresholds,
    decode_action_states,
    format_phases,
    load_keybinds,
    segment_action_phases,
    summarize_segment,
)
from gamehorizon_bench_offline.schema import InstructionLevel, Scene
from gamehorizon_bench_offline.segment import InstructionSegment, build_hierarchy


@dataclass
class AlignedSegment:
    segment: InstructionSegment
    action_summary: str
    action_phases: List[ActionPhase] = field(default_factory=list)
    children: List["AlignedSegment"] = field(default_factory=list)

    @property
    def level(self) -> InstructionLevel:
        return self.segment.level

    @property
    def instruction(self) -> str:
        return self.segment.instruction

    def phases_text(self) -> str:
        return format_phases(self.action_phases)


@dataclass
class AlignedHierarchy:
    """Full L2 -> L1 tree where every node carries aligned actions."""

    roots: List[AlignedSegment]
    states: List[ActionState]


def _wrap(
    seg: InstructionSegment,
    states: Sequence[ActionState],
    keybinds: Dict[str, str],
    fps: float,
    phase_levels: Set[InstructionLevel],
    min_phase_frames: int,
    deadzone: float,
) -> AlignedSegment:
    slice_states = states[seg.start_pos : seg.end_pos + 1]
    phases: List[ActionPhase] = []
    if seg.level in phase_levels:
        phases = segment_action_phases(
            slice_states, keybinds, fps, min_frames=min_phase_frames, deadzone=deadzone
        )
    node = AlignedSegment(
        segment=seg,
        action_summary=summarize_segment(slice_states, keybinds, deadzone=deadzone),
        action_phases=phases,
    )
    node.children = [
        _wrap(c, states, keybinds, fps, phase_levels, min_phase_frames, deadzone)
        for c in seg.children
    ]
    return node


def align_scene(
    scene: Scene,
    keybinds: Optional[Dict[str, str]] = None,
    states: Optional[Sequence[ActionState]] = None,
    phase_levels: Optional[Set[InstructionLevel]] = None,
    min_phase_frames: int = 2,
) -> AlignedHierarchy:
    """Build the L2->L1 hierarchy and attach ground-truth actions to it."""
    if keybinds is None:
        keybinds = load_keybinds(scene.game)
    if states is None:
        states = decode_action_states(scene)
    if phase_levels is None:
        phase_levels = {InstructionLevel.L1}
    deadzone, _phase_min = camera_thresholds(scene.game)

    hierarchy = build_hierarchy(scene)
    roots = [
        _wrap(r, states, keybinds, scene.fps, phase_levels, min_phase_frames, deadzone)
        for r in hierarchy.roots
    ]
    return AlignedHierarchy(roots=roots, states=list(states))


def format_aligned(hierarchy: AlignedHierarchy, max_l1_per_l2: int = 3) -> str:
    """Pretty-print the aligned tree: instruction (goal) + actions (means)."""
    lines: List[str] = []
    for r2 in hierarchy.roots:
        lines.append(f"L2 [{r2.segment.start_s:.0f}-{r2.segment.end_s:.0f}s] {r2.instruction}")
        lines.append(f"    actions: {r2.action_summary}")
        for j, r1 in enumerate(r2.children):
            if j >= max_l1_per_l2:
                lines.append(f"      ... (+{len(r2.children) - max_l1_per_l2} more L1)")
                break
            lines.append(f"      L1 [{r1.segment.start_s:.1f}-{r1.segment.end_s:.1f}s] {r1.instruction}")
            for ph in r1.action_phases:
                lines.append(f"          {ph.start_s:.1f}-{ph.end_s:.1f}s: {ph.label()}")
    return "\n".join(lines)

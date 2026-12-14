"""Instruction segmentation + 2-level (L2 -> L1) hierarchy.

The final corpus has only L1 (fine) and L2 (mid) instructions — same as the old
Minecraft VPT batch (Macro/L3 existed only in the demo). Task2 (decomposition)
uses L2->L1; Task3 (consistency) uses Mid(L2)/Fine(L1)[+Actions].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

from gamehorizon_bench_offline.schema import FrameAnn, InstructionLevel, Scene


@dataclass
class InstructionSegment:
    """A maximal run of consecutive frames sharing the same instruction text
    at one level. ``start_pos``/``end_pos`` index into ``scene.frames``."""

    level: InstructionLevel
    instruction: str
    start_pos: int
    end_pos: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    children: List["InstructionSegment"] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return self.end_pos - self.start_pos + 1

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def frames(self, scene: Scene) -> List[FrameAnn]:
        return scene.frames[self.start_pos : self.end_pos + 1]

    def overlap(self, other: "InstructionSegment") -> int:
        lo = max(self.start_pos, other.start_pos)
        hi = min(self.end_pos, other.end_pos)
        return max(0, hi - lo + 1)


@dataclass
class Hierarchy:
    """The two-level instruction tree of a scene (L2 roots -> L1)."""

    l1: List[InstructionSegment]
    l2: List[InstructionSegment]

    @property
    def roots(self) -> List[InstructionSegment]:
        return self.l2


def segment_by_level(scene: Scene, level: InstructionLevel) -> List[InstructionSegment]:
    """Group consecutive frames with identical instruction text into segments.

    A recurring instruction that appears in non-adjacent spans yields multiple
    segments (one per contiguous run), which is what we want temporally.
    """
    segments: List[InstructionSegment] = []
    frames = scene.frames
    if not frames:
        return segments

    base_ns = frames[0].timestamp_ns
    start = 0
    for i in range(1, len(frames) + 1):
        at_end = i == len(frames)
        changed = not at_end and frames[i].instruction(level) != frames[start].instruction(level)
        if at_end or changed:
            text = frames[start].instruction(level)
            if text not in (None, ""):
                end = i - 1
                segments.append(
                    InstructionSegment(
                        level=level,
                        instruction=text,
                        start_pos=start,
                        end_pos=end,
                        start_frame=frames[start].frame_index,
                        end_frame=frames[end].frame_index,
                        start_s=(frames[start].timestamp_ns - base_ns) / 1e9,
                        end_s=(frames[end].timestamp_ns - base_ns) / 1e9,
                    )
                )
            start = i
    return segments


def _assign_children(
    parents: Sequence[InstructionSegment], children: Sequence[InstructionSegment]
) -> None:
    """Attach each child to the parent with the largest frame overlap."""
    for child in children:
        best = None
        best_overlap = 0
        for parent in parents:
            ov = parent.overlap(child)
            if ov > best_overlap:
                best_overlap = ov
                best = parent
        if best is not None:
            best.children.append(child)


def build_hierarchy(scene: Scene) -> Hierarchy:
    """Segment L2 + L1 and nest L1 under its overlapping L2 parent."""
    l1 = segment_by_level(scene, InstructionLevel.L1)
    l2 = segment_by_level(scene, InstructionLevel.L2)
    _assign_children(l2, l1)
    return Hierarchy(l1=l1, l2=l2)


def format_hierarchy(hierarchy: Hierarchy, max_l1_per_l2: int = 4) -> str:
    """Pretty-print the instruction tree (truncating L1 lists for readability)."""
    lines: List[str] = []
    for r2 in hierarchy.roots:
        lines.append(f"L2 [{r2.start_s:.0f}-{r2.end_s:.0f}s] {r2.instruction}")
        for j, r1 in enumerate(r2.children):
            if j >= max_l1_per_l2:
                lines.append(f"    ... (+{len(r2.children) - max_l1_per_l2} more L1)")
                break
            lines.append(f"    L1 [{r1.start_s:.0f}-{r1.end_s:.0f}s] {r1.instruction}")
    return "\n".join(lines)

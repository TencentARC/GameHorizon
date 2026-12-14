"""Generate aligned-250 variants from the frozen main lines.

For each task we freeze a per-game-proportional 250-item subset of the main
line, then re-render each frozen anchor under the variant's input/output setting.
Variants that share a prediction target reuse the SAME options/answer (only the
prompt changes); variants with a different target/output build their own MCQ on
the same anchor.

  Task1 (main = C): B,D reuse C's options (current-target, only prompt differs);
                    A/E,F,G build a next-target MCQ per anchor (real distractors).
  Task2 (main = decomposition): variant A = the 250 subset; variant B = summary
                    (abstraction) on the same L2 parents (LLM fallback).
  Task3 (main = consistency+action): variant A = the 250 subset; variant B =
                    no-action (Mid|Fine only) on the same anchors (LLM pair_fn).

Usage:
  PYTHONPATH=. python build_variants.py --task t1 --n 250
  PYTHONPATH=. python build_variants.py --task t2 --n 250   # needs API
  PYTHONPATH=. python build_variants.py --task t3 --n 250   # needs API
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from gamehorizon_bench_offline.games import display_name
from gamehorizon_bench_offline.loader import load_index, load_scene
from gamehorizon_bench_offline.schema import InstructionLevel
from gamehorizon_bench_offline.tasks.base import BenchItem, load_items, save_items
from build_items import write_questions_md


def _stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def freeze_subset(items: List[BenchItem], n: int, seed: int) -> List[BenchItem]:
    """Per-game-proportional subset of n items (largest-remainder), stable order."""
    by_game: Dict[str, List[BenchItem]] = defaultdict(list)
    for it in items:
        by_game[it.game].append(it)
    total = len(items)
    raw = {g: n * len(v) / total for g, v in by_game.items()}
    floor = {g: int(v) for g, v in raw.items()}
    rem = n - sum(floor.values())
    for g in sorted(by_game, key=lambda g: raw[g] - floor[g], reverse=True)[:rem]:
        floor[g] += 1
    rng = random.Random(seed)
    out: List[BenchItem] = []
    for g in sorted(by_game):
        pool = by_game[g][:]
        rng.shuffle(pool)
        out.extend(pool[: floor[g]])
    return out


def _entry_map(index):
    return {e["scene"]: e for e in index}


# ---- Task1 variants -------------------------------------------------------

def build_t1_variants(main_items: List[BenchItem], index, n: int, seed: int) -> Dict[str, List[BenchItem]]:
    """Freeze n anchors that are valid for BOTH current- and next-target, so all
    seven variants (A-G) align to exactly the same n items."""
    from gamehorizon_bench_offline.actions import (
        camera_thresholds, compact_action_sequence, decode_action_states,
        load_keybinds, segment_action_phases,
    )
    from gamehorizon_bench_offline.segment import build_hierarchy, segment_by_level
    from gamehorizon_bench_offline.tasks.base import build_mcq, length_matched_distractors
    from gamehorizon_bench_offline.tasks.t1_temporal import _PREFIX, _TAIL, _seq_len

    emap = _entry_map(index)
    # scene-level cache of everything needed (computed once per scene)
    sc_cache: Dict[str, dict] = {}

    def scene_data(name):
        if name not in sc_cache:
            sc = load_scene(emap[name])
            kb = load_keybinds(sc.game)
            states = decode_action_states(sc)
            dz, pm = camera_thresholds(sc.game)
            segs = segment_by_level(sc, InstructionLevel.L1)
            l2segs = build_hierarchy(sc).l2

            def seq_of(s):
                ph = segment_action_phases(states[s.start_pos:s.end_pos + 1], kb, sc.fps, deadzone=dz)
                return compact_action_sequence(ph, camera_min=pm, deadzone=dz)
            seqs = [seq_of(s) for s in segs]
            sc_cache[name] = dict(sc=sc, segs=segs, l2segs=l2segs, seqs=seqs)
        return sc_cache[name]

    def l2_of(cur, l2segs):
        best, txt = 0, None
        for p in l2segs:
            ov = p.overlap(cur)
            if ov > best:
                best, txt = ov, p.instruction
        return txt

    # phase 1: precompute per main item its cur/next context + next MCQ (eligibility)
    recs: Dict[str, dict] = {}
    for it in main_items:
        sd = scene_data(it.scene_name)
        segs, seqs, l2segs = sd["segs"], sd["seqs"], sd["l2segs"]
        cur_pos = it.frame_sources[0].start_pos
        idx = next((i for i, s in enumerate(segs) if s.start_pos == cur_pos), None)
        if idx is None:
            continue
        l1 = it.meta.get("cur_instruction") or segs[idx].instruction
        l2 = l2_of(segs[idx], l2segs)
        next_opt = next_ans = None
        if idx + 1 < len(segs) and seqs[idx + 1] and seqs[idx + 1] != "No action (idle)":
            correct = seqs[idx + 1]
            far = [j for j in range(len(segs)) if abs(j - (idx + 1)) > 3]
            pool = [seqs[j] for j in far if seqs[j] and seqs[j] != "No action (idle)"]
            rng = random.Random(_stable_seed(seed, it.id))
            d = length_matched_distractors(pool, correct, 3, rng, _seq_len)
            if len(d) == 3:
                next_opt, next_ans = build_mcq(correct, d, rng)
        recs[it.id] = dict(item=it, l1=l1, l2=l2, next_opt=next_opt, next_ans=next_ans)

    # phase 2: freeze n from NEXT-ELIGIBLE anchors so all A-G align to the same set
    eligible = [recs[i]["item"] for i in recs if recs[i]["next_opt"] is not None]
    frozen = freeze_subset(eligible, n, seed)
    print(f"  eligible(next-valid)={len(eligible)}  frozen={len(frozen)}")

    # phase 3: emit all seven variants on the frozen anchors
    out: Dict[str, List[BenchItem]] = defaultdict(list)
    for it in frozen:
        r = recs[it.id]
        l1, l2 = r["l1"], r["l2"]
        game_disp = display_name(it.game)
        for lv, cfg, tgt, opts, ans in (
            ("B", "frames", "current", it.options, it.answer_index),
            ("C", "frames_instruction", "current", it.options, it.answer_index),
            ("D", "frames_instruction_l1l2", "current", it.options, it.answer_index),
            ("A", "frames", "next", r["next_opt"], r["next_ans"]),
            ("E", "frames", "next", r["next_opt"], r["next_ans"]),
            ("F", "frames_instruction", "next", r["next_opt"], r["next_ans"]),
            ("G", "frames_instruction_l1l2", "next", r["next_opt"], r["next_ans"]),
        ):
            q = _PREFIX[cfg].format(game=game_disp, l1=l1, l2=l2) + _TAIL[tgt]
            out[lv].append(BenchItem(
                task="T1_temporal", level="level_1", game=it.game, scene_name=it.scene_name,
                question=q, options=list(opts), answer_index=ans,
                frame_sources=copy.deepcopy(it.frame_sources),
                meta={"variant": lv, "input_config": cfg, "target": tgt, "aligned_id": it.id},
            ))
    return out


# ---- Task2 / Task3 variant B (need an LLM) --------------------------------

def build_t2_variant_b(frozen: List[BenchItem], index, seed: int) -> List[BenchItem]:
    """Summary (abstraction) on the same L2 parents as the frozen decomposition."""
    from gamehorizon_bench_offline.segment import build_hierarchy
    from gamehorizon_bench_offline.tasks.base import build_mcq, length_matched_distractors
    from gamehorizon_bench_offline.tasks.t2_abstraction import (
        _dedup_ordered, _take_uniform, _word_len, _QUESTION, collect_instruction_pool,
    )
    from gamehorizon_bench_offline.distractors import make_perturbation_fn
    from gamehorizon_bench_offline.models.client import OpenAICompatibleClient

    client = OpenAICompatibleClient("gemini-3.6-flash", temperature=0.7, max_retries=3)
    emap = _entry_map(index)
    scene_cache: Dict[str, object] = {}
    all_scenes = None

    def get_scene(name):
        if name not in scene_cache:
            scene_cache[name] = load_scene(emap[name])
        return scene_cache[name]

    # same-game L2 pools (from all scenes) for distractors
    pools: Dict[str, List[str]] = {}

    def game_pool(game):
        nonlocal all_scenes
        if game not in pools:
            if all_scenes is None:
                all_scenes = [load_scene(e) for e in index]
            pools[game] = collect_instruction_pool(
                [s for s in all_scenes if s.game == game], InstructionLevel.L2)
        return pools[game]

    out: List[BenchItem] = []
    for it in frozen:
        sc = get_scene(it.scene_name)
        parent_pos = it.frame_sources[0].start_pos
        h = build_hierarchy(sc)
        parent = next((p for p in h.l2 if p.start_pos == parent_pos), None)
        if parent is None or not parent.children:
            continue
        correct = parent.instruction
        subs = _dedup_ordered([c.instruction for c in parent.children])
        subgoals = _take_uniform(subs, min(8, len(subs)))
        rng = random.Random(_stable_seed(seed, it.id))
        pool = [t for t in game_pool(sc.game) if t != correct]
        distractors = length_matched_distractors(pool, correct, 3, rng, _word_len)
        gen = []
        if len(distractors) < 3:
            fn = make_perturbation_fn(client, sc.game)
            gen = fn(InstructionLevel.L2, correct, [correct, *distractors], 3 - len(distractors))
            distractors = [*distractors, *gen][:3]
        if len(distractors) < 3:
            continue
        options, ans = build_mcq(correct, distractors, rng)
        subgoal_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(subgoals))
        out.append(BenchItem(
            task="T2_abstraction", level="level_2", game=sc.game, scene_name=it.scene_name,
            question=_QUESTION.format(game=display_name(sc.game), subgoals=subgoal_text),
            options=options, answer_index=ans,
            frame_sources=copy.deepcopy(it.frame_sources),
            meta={"variant": "B_summary", "direction": "L1->L2", "aligned_id": it.id,
                  "generated_options": gen},
        ))
    return out


def build_t3_variant_b(frozen: List[BenchItem], index, seed: int, parallel: int) -> List[BenchItem]:
    """No-action (Mid|Fine only) on the same anchors as the frozen with-action items."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from gamehorizon_bench_offline.segment import build_hierarchy
    from gamehorizon_bench_offline.tasks.t3_consistency import _render_pair, _QUESTION_PAIR
    from gamehorizon_bench_offline.distractors import make_pair_fn
    from gamehorizon_bench_offline.models.client import OpenAICompatibleClient

    client = OpenAICompatibleClient("gemini-3.6-flash", temperature=0.7, max_retries=3)
    emap = _entry_map(index)
    pair_fns: Dict[str, object] = {}

    def get_fn(game):
        if game not in pair_fns:
            pair_fns[game] = make_pair_fn(client, game)
        return pair_fns[game]

    def one(it: BenchItem):
        sc = load_scene(emap[it.scene_name])
        l1_pos = it.frame_sources[0].start_pos
        h = build_hierarchy(sc)
        # find the L1 seg at l1_pos and its L2 parent
        l1seg = next((s for s in h.l1 if s.start_pos == l1_pos), None)
        if l1seg is None:
            return None
        parent = None; best = 0
        for p in h.l2:
            ov = p.overlap(l1seg)
            if ov > best:
                best, parent = ov, p
        if parent is None:
            return None
        correct = _render_pair(parent.instruction, l1seg.instruction)
        alts = get_fn(sc.game)(correct, 3)
        if len(alts) < 3:
            return None
        rng = random.Random(_stable_seed(seed, it.id))
        options = [correct, *alts[:3]]
        order = list(range(4)); rng.shuffle(order)
        shuffled = [options[i] for i in order]; ans = order.index(0)
        return BenchItem(
            task="T3_consistency", level="hierarchy", game=sc.game, scene_name=it.scene_name,
            question=_QUESTION_PAIR.format(game=display_name(sc.game)),
            options=shuffled, answer_index=ans,
            frame_sources=copy.deepcopy(it.frame_sources),
            meta={"variant": "B_no_action", "with_action": False, "aligned_id": it.id},
        )

    out: List[BenchItem] = []
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = [ex.submit(one, it) for it in frozen]
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                out.append(r)
            done += 1
            if done % 25 == 0 or done == len(frozen):
                print(f"  t3B {done}/{len(frozen)} got={len(out)}", flush=True)
    return out


def _save(items, out_dir: Path, name: str):
    save_items(items, str(out_dir / f"{name}_items.jsonl"))
    write_questions_md(items, out_dir / f"{name}_questions.md")
    print(f"  wrote {len(items):4d} -> {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["t1", "t2", "t3"])
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--parallel", type=int, default=50)
    ap.add_argument("--items_dir", default="items")
    args = ap.parse_args()

    out_dir = Path(args.items_dir)
    index = load_index()

    if args.task == "t1":
        main_items = load_items(str(out_dir / "t1_main_items.jsonl"))
        print(f"[t1 variants] main={len(main_items)} target n={args.n}")
        groups = build_t1_variants(main_items, index, args.n, args.seed)
        for letter_v in "ABCDEFG":
            _save(groups.get(letter_v, []), out_dir, f"t1_variant_{letter_v}")

    elif args.task == "t2":
        main_items = load_items(str(out_dir / "t2_main_items.jsonl"))
        frozen = freeze_subset(main_items, args.n, args.seed)
        print(f"[t2 variants] frozen={len(frozen)}")
        _save(frozen, out_dir, "t2_variant_A_decomposition")
        vb = build_t2_variant_b(frozen, index, args.seed)
        _save(vb, out_dir, "t2_variant_B_summary")

    elif args.task == "t3":
        main_items = load_items(str(out_dir / "t3_main_items.jsonl"))
        frozen = freeze_subset(main_items, args.n, args.seed)
        print(f"[t3 variants] frozen={len(frozen)}")
        _save(frozen, out_dir, "t3_variant_A_action")
        vb = build_t3_variant_b(frozen, index, args.seed, args.parallel)
        _save(vb, out_dir, "t3_variant_B_no_action")


if __name__ == "__main__":
    main()

"""Orchestrate benchmark item generation across games.

Per-game quotas are proportional to each game's valid scene count (Q3). For each
task we iterate a game's scenes, build candidate items per scene, and draw items
(capped per scene for diversity) until the game's quota is met. Outputs a JSONL
item file + a human-readable questions.md.

This module handles MAIN lines. Variant (aligned-250) generation reuses the
frozen ids emitted here (see build_variants.py, later).

Usage (Task1 main, no API needed):
  PYTHONPATH=. python build_items.py --task t1 --total 1000 --out_dir items
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from concurrent.futures import ThreadPoolExecutor, as_completed

from gamehorizon_bench_offline.games import GAMES
from gamehorizon_bench_offline.loader import load_index, load_scene, scene_key
from gamehorizon_bench_offline.schema import Scene
from gamehorizon_bench_offline.tasks.base import BenchItem, letter, save_items


def scenes_by_game(index: List[dict]) -> Dict[str, List[dict]]:
    by = defaultdict(list)
    for e in index:
        by[e["game"]].append(e)
    return by


def _stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def scene_rng(seed: int, entry: dict) -> random.Random:
    """Per-scene RNG: reproducible, thread-safe, and distinct across scenes."""
    digest = hashlib.sha256(f"{seed}:{scene_key(entry)}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def compute_quota(by_game: Dict[str, List[dict]], total: int) -> Dict[str, int]:
    """Allocate `total` items across games proportional to valid scene count,
    with largest-remainder rounding so the sum is exactly `total`."""
    counts = {g: len(v) for g, v in by_game.items()}
    n = sum(counts.values())
    raw = {g: total * c / n for g, c in counts.items()}
    floor = {g: int(v) for g, v in raw.items()}
    rem = total - sum(floor.values())
    # distribute remainder to largest fractional parts
    order = sorted(counts, key=lambda g: raw[g] - floor[g], reverse=True)
    for g in order[:rem]:
        floor[g] += 1
    return floor


def generate_task(
    index: List[dict],
    build_fn: Callable[[Scene, random.Random], List[BenchItem]],
    total: int,
    seed: int = 7,
    max_per_scene: Optional[int] = None,
) -> List[BenchItem]:
    """Build items to hit a per-game quota (proportional to valid scene count).

    For each game, scenes are visited in a fixed shuffled order; from each scene
    we take up to `max_per_scene` items (auto-set from quota/#scenes if None),
    looping over scenes until the quota is met or candidates run out."""
    by_game = scenes_by_game(index)
    quota = compute_quota(by_game, total)
    rng = random.Random(seed)
    all_items: List[BenchItem] = []

    for game in sorted(by_game):
        need = quota[game]
        entries = by_game[game][:]
        random.Random(_stable_seed(seed, game)).shuffle(entries)
        cap = max_per_scene or max(1, -(-need // max(1, len(entries))))  # ceil

        # build per-scene candidate lists lazily, then round-robin draw
        game_items: List[BenchItem] = []
        per_scene: List[List[BenchItem]] = []
        for e in entries:
            sc = load_scene(e)
            # Seed per scene: a shared `seed` here would make every scene reuse
            # the same permutation sequence, so an item's answer slot would be
            # predictable from its rank within the scene.
            cand = build_fn(sc, scene_rng(seed, e))
            scene_rng(seed + 1, e).shuffle(cand)
            per_scene.append(cand)

        # round-robin: take up to `cap` from each scene per pass, multiple passes
        taken_per = [0] * len(per_scene)
        progressed = True
        while len(game_items) < need and progressed:
            progressed = False
            for si, cand in enumerate(per_scene):
                if len(game_items) >= need:
                    break
                if taken_per[si] < len(cand) and taken_per[si] < cap:
                    game_items.append(cand[taken_per[si]])
                    taken_per[si] += 1
                    progressed = True
            # if capped everywhere but still short, lift the cap and continue
            if not progressed and per_scene and cap < max(len(c) for c in per_scene):
                cap += 1
                progressed = True

        all_items.extend(game_items[:need])
        print(f"  {game:22} quota={need:4d}  scenes={len(entries)}  got={min(len(game_items),need)}",
              flush=True)

    rng.shuffle(all_items)
    return all_items


def write_questions_md(items: Sequence[BenchItem], path: Path) -> None:
    lines: List[str] = [f"# {path.stem}  ({len(items)} items)", ""]
    for it in items:
        lines.append(f"### [{it.game}] {it.id}  ({it.task}, {it.level})")
        lines.append(f"- scene: {it.scene_name}")
        fs = it.frame_sources[0] if it.frame_sources else None
        if fs:
            lines.append(f"- span: {fs.start_time_s:.1f}-{fs.end_time_s:.1f}s")
        lines.append(f"- Q: {it.question}")
        for i, o in enumerate(it.options):
            mark = "  ✅" if i == it.answer_index else ""
            lines.append(f"    {letter(i)}. {o}{mark}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---- Distractor client (per-game fns cached) ------------------------------

_DISTRACTOR_MODEL = "gemini-3.6-flash"
_client = None
_perturb_cache: Dict[str, Callable] = {}
_pair_bundle_cache: Dict[str, Callable] = {}


def _get_client():
    global _client
    if _client is None:
        from gamehorizon_bench_offline.models.client import OpenAICompatibleClient
        _client = OpenAICompatibleClient(_DISTRACTOR_MODEL, temperature=0.7, max_retries=3)
    return _client


def _perturb_fn(game: str):
    if game not in _perturb_cache:
        from gamehorizon_bench_offline.distractors import make_perturbation_fn
        _perturb_cache[game] = make_perturbation_fn(_get_client(), game)
    return _perturb_cache[game]


def _pair_bundle_gen(game: str):
    if game not in _pair_bundle_cache:
        from gamehorizon_bench_offline.distractors import make_pair_bundle_fn
        _pair_bundle_cache[game] = make_pair_bundle_fn(_get_client(), game)
    return _pair_bundle_cache[game]


# ---- task builders --------------------------------------------------------

def _t1_main_build(scene: Scene, rng: random.Random) -> List[BenchItem]:
    from gamehorizon_bench_offline.tasks.t1_temporal import build_t1_items, VARIANT_GRID, MAIN_VARIANT
    cfg, tgt = VARIANT_GRID[MAIN_VARIANT]
    return build_t1_items(scene, input_config=cfg, target=tgt, rng=rng)


def _t2_main_build(scene: Scene, rng: random.Random) -> List[BenchItem]:
    from gamehorizon_bench_offline.tasks.t2_decomposition import build_t2_decomposition_items
    return build_t2_decomposition_items(scene, rng=rng, distractor_fn=_perturb_fn(scene.game))


def generate_task3(index: List[dict], total: int, seed: int, parallel: int) -> List[BenchItem]:
    """Task3 consistency (LLM-heavy). 3 phases: (1) build capped anchor specs
    per scene without the LLM, (2) select to per-game quota, (3) generate coherent
    distractors in parallel."""
    from gamehorizon_bench_offline.tasks.t3_consistency import build_t3_consistency_items

    by_game = scenes_by_game(index)
    quota = compute_quota(by_game, total)
    rng = random.Random(seed)

    # per game: cap per scene so we don't over-call the LLM
    selected: List[tuple] = []  # (game, entry, cap)
    for game in sorted(by_game):
        entries = by_game[game][:]
        random.Random(_stable_seed(seed, game)).shuffle(entries)
        need = quota[game]
        cap = max(1, -(-need // max(1, len(entries))))  # ceil
        # round-robin allotment: give each scene `cap`, trim to `need`
        alloc = {}
        rem = need
        while rem > 0:
            progressed = False
            for e in entries:
                if rem <= 0:
                    break
                cur = alloc.get(scene_key(e), 0)
                if cur < cap:
                    alloc[scene_key(e)] = cur + 1
                    rem -= 1
                    progressed = True
            if not progressed:
                cap += 1
        for e in entries:
            k = scene_key(e)
            if alloc.get(k):
                selected.append((game, e, alloc[k]))

    # build items per selected scene (LLM inside build fn); parallelize across scenes
    def one(spec):
        game, entry, cap = spec
        sc = load_scene(entry)
        return build_t3_consistency_items(
            sc, rng=scene_rng(seed, entry), with_action=True,
            pair_bundle_fn=_pair_bundle_gen(game), max_items=cap,
        )

    all_items: List[BenchItem] = []
    got_by_game: Dict[str, int] = defaultdict(int)
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, s): s for s in selected}
        done = 0
        for fut in as_completed(futs):
            g = futs[fut][0]
            items = fut.result()
            all_items.extend(items)
            got_by_game[g] += len(items)
            done += 1
            if done % 20 == 0 or done == len(selected):
                print(f"  scenes {done}/{len(selected)}  items={len(all_items)}", flush=True)

    # trim to exact per-game quota
    final: List[BenchItem] = []
    kept = defaultdict(int)
    rng.shuffle(all_items)
    for it in all_items:
        if kept[it.game] < quota[it.game]:
            final.append(it)
            kept[it.game] += 1
    rng.shuffle(final)
    for g in sorted(quota):
        print(f"  {g:22} quota={quota[g]:4d}  got={kept[g]}", flush=True)
    return final


TASKS = {
    "t1": ("t1_main", _t1_main_build),
    "t2": ("t2_main", _t2_main_build),
}


def main() -> None:
    global _DISTRACTOR_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["t1", "t2", "t3"])
    ap.add_argument("--total", type=int, default=1000)
    ap.add_argument("--out_dir", default="items")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max_per_scene", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=50, help="Task3 LLM concurrency")
    ap.add_argument("--distractor_model", default="gemini-3.6-flash",
                    help="model for distractor generation")
    args = ap.parse_args()

    _DISTRACTOR_MODEL = args.distractor_model
    index = load_index()
    print(f"[build] task={args.task} total={args.total} model={_DISTRACTOR_MODEL} parallel={args.parallel}")

    if args.task == "t3":
        name = "t3_main"
        items = generate_task3(index, args.total, seed=args.seed, parallel=args.parallel)
    else:
        name, build_fn = TASKS[args.task]
        items = generate_task(index, build_fn, args.total, seed=args.seed,
                              max_per_scene=args.max_per_scene or None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{name}_items.jsonl"
    save_items(items, str(jsonl))
    write_questions_md(items, out_dir / f"{name}_questions.md")
    (out_dir / f"{name}_ids.json").write_text(
        json.dumps({"ids": [it.id for it in items]}, ensure_ascii=False), encoding="utf-8")
    print(f"\n[build] wrote {len(items)} items -> {jsonl}")
    by_game = defaultdict(int)
    for it in items:
        by_game[it.game] += 1
    for g in sorted(by_game):
        print(f"  {g:22} {by_game[g]}")


if __name__ == "__main__":
    main()

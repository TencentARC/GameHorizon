"""Evaluate models on a final-benchmark item file.

Each item's FrameSource carries a VIDEO-TIME span; at eval time we sample K
timestamps uniformly across the span (per the model's frame budget) and decode
them from the gameplay video (ffmpeg seek). Scoring follows the leaderboard rule:
API errors (ok=False) are EXCLUDED from the denominator; unparsed answers
(ok=True, pred=None) count as WRONG.

Usage:
  export OPENAI_BASE_URL=https://your-endpoint/v1
  export OPENAI_API_KEY=...
  PYTHONPATH=. python run_eval.py \
      --items items/t1_main_items.jsonl \
      --video-root /path/to/GameHorizon-Bench-Offline \
      --models your-model --max_frames 8 --parallel 16 --out_dir results
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence

from gamehorizon_bench_offline.models.base import MockClient
from gamehorizon_bench_offline.tasks.base import BenchItem, apply_video_root, load_items, missing_videos
from gamehorizon_bench_offline.video import frame_data_url_at


def resolve_urls(item: BenchItem, max_frames: int) -> List[str]:
    """Sample up to max_frames timestamps across the item's frame span(s) and
    decode them from video by time. Frames split evenly across sources."""
    urls: List[str] = []
    fss = item.frame_sources
    if not fss:
        return urls
    per = max(1, max_frames // len(fss))
    for fs in fss:
        for t in fs.sample_times(per):
            u = frame_data_url_at(fs.video_path, t, max_side=256)
            if u:
                urls.append(u)
    return urls


def make_client(model: str, max_frames: int, retries: int = 6, backoff: float = 4.0):
    if model.startswith("mock-"):
        return MockClient(model[len("mock-"):])
    from gamehorizon_bench_offline.models.client import OpenAICompatibleClient
    return OpenAICompatibleClient(model, max_frames=max_frames, temperature=0.0,
                       max_retries=retries, backoff=backoff)


def acc_over(results: Dict[str, dict]) -> tuple:
    """(acc, n_total, n_unparsed, n_api_errors). API errors excluded from
    denominator; unparsed counts as wrong."""
    sub = list(results.values())
    n_total = len(sub)
    scored = [r for r in sub if r.get("ok")]
    correct = sum(1 for r in scored if r.get("correct"))
    unparsed = sum(1 for r in scored if r.get("pred") is None)
    errors = sum(1 for r in sub if not r.get("ok"))
    acc = correct / len(scored) if scored else 0.0
    return acc, n_total, unparsed, errors


def per_game_acc(items: Sequence[BenchItem], results: Dict[str, dict]) -> Dict[str, tuple]:
    by_game_res: Dict[str, Dict[str, dict]] = defaultdict(dict)
    idmap = {it.id: it for it in items}
    for iid, r in results.items():
        g = idmap[iid].game if iid in idmap else "?"
        by_game_res[g][iid] = r
    return {g: acc_over(res) for g, res in by_game_res.items()}


def eval_items(items: Sequence[BenchItem], client, max_frames: int, parallel: int,
               no_frames: bool, desc: str) -> Dict[str, dict]:
    is_mock = isinstance(client, MockClient)

    def one(it: BenchItem):
        try:
            imgs = [] if (is_mock or no_frames) else resolve_urls(it, max_frames)
            if is_mock:
                resp = client.answer_mcq(it.question, it.options, imgs, answer_index=it.answer_index)
            else:
                resp = client.answer_mcq(it.question, it.options, imgs)
            return it.id, resp.choice_index, resp.ok, it.answer_index
        except Exception:  # noqa: BLE001 - never let one item kill the run; mark as API error
            return it.id, None, False, it.answer_index

    results: Dict[str, dict] = {}
    workers = min(parallel, max(1, len(items)))
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, it) for it in items]
        it_iter = as_completed(futs)
        if tqdm is not None:
            it_iter = tqdm(it_iter, total=len(futs), desc=desc, unit="q",
                           dynamic_ncols=True, mininterval=1.0)
        for fut in it_iter:
            iid, pred, ok, ans = fut.result()
            results[iid] = {"correct": pred == ans, "pred": pred, "ans": ans, "ok": ok}
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="items jsonl to evaluate")
    ap.add_argument("--video-root", default="",
                    help="directory that contains videos/, joined to relative item paths")
    ap.add_argument("--models", default="mock-random")
    ap.add_argument("--max_frames", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--no_frames", action="store_true", help="text-only ablation")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--skip_existing", action="store_true",
                    help="skip a model if its result json already exists (resume)")
    args = ap.parse_args()

    items = apply_video_root(load_items(args.items), args.video_root)
    if args.limit:
        items = items[: args.limit]
    if not args.no_frames:
        missing = missing_videos(items)
        if missing:
            raise SystemExit(f"{len(missing)} videos not found, e.g. {missing[0]}. Check --video-root.")
    stem = Path(args.items).stem.replace("_items", "")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        safe0 = model.replace("/", "_")
        if args.skip_existing and (out_dir / f"{stem}_{safe0}.json").exists():
            print(f"[eval] {stem} · {model} · SKIP (result exists)", flush=True)
            continue
        t0 = time.time()
        client = make_client(model, args.max_frames, retries=args.retries)
        mf = getattr(client, "max_frames", args.max_frames)
        print(f"[eval] {stem} · {model} · {len(items)} items · max_frames={mf}", flush=True)
        results = eval_items(items, client, mf, args.parallel, args.no_frames, f"{stem}/{model}")
        acc, n, unp, err = acc_over(results)
        pg = per_game_acc(items, results)
        secs = round(time.time() - t0, 1)

        full = {
            "items_file": args.items, "task": stem, "model": model,
            "max_frames": mf, "secs": secs,
            "main": {"full_acc": acc, "n": n, "unparsed": unp, "errors": err},
            "per_game": {g: {"acc": a[0], "n": a[1], "unparsed": a[2], "errors": a[3]}
                         for g, a in sorted(pg.items())},
            "per_item": results,
        }
        safe = model.replace("/", "_")
        out = out_dir / f"{stem}_{safe}.json"
        out.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[eval] {stem} · {model}  acc={acc:.3f} n={n} unparsed={unp} errors={err} "
              f"({secs}s)\n  -> {out}", flush=True)


if __name__ == "__main__":
    main()

"""Retry failed (API-error) items in eval result JSONs and merge back.

The scoring rule EXCLUDES API errors (ok=False) from the denominator, so failed
items shrink n. This re-runs only the ok=False items for each result file,
merges the fresh outcomes into per_item, recomputes main + per_game, and
rewrites the JSON. Unparsed answers (ok=True, pred=None) are legitimately WRONG
and are NOT retried by default (use --include_unparsed to also retry them).

Usage:
  export OPENAI_BASE_URL=... OPENAI_API_KEY=...
  PYTHONPATH=. python retry_eval_errors.py \
      --results_dir results --video-root /path/to/GameHorizon-Bench-Offline --parallel 16
  # single file:
  PYTHONPATH=. python retry_eval_errors.py --result <path.json> --video-root ...
  # dry run:
  PYTHONPATH=. python retry_eval_errors.py --task t1_main --dry-run
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List

from gamehorizon_bench_offline.tasks.base import apply_video_root, load_items, missing_videos
from run_eval import acc_over, eval_items, make_client, per_game_acc


def _failed_ids(per_item: Dict[str, dict], include_unparsed: bool) -> List[str]:
    out = []
    for iid, r in per_item.items():
        if not r.get("ok"):
            out.append(iid)
        elif include_unparsed and r.get("pred") is None:
            out.append(iid)
    return sorted(out)


def retry_file(path: Path, parallel: int, retries: int, include_unparsed: bool,
               dry_run: bool, video_root: str) -> int:
    d = json.loads(path.read_text(encoding="utf-8"))
    per_item = d.get("per_item", {})
    fails = _failed_ids(per_item, include_unparsed)
    model = d["model"]
    if not fails:
        print(f"  [{path.name}] no {'errors/unparsed' if include_unparsed else 'errors'} — skip")
        return 0
    print(f"  [{path.name}] retry {len(fails)} items (model={model})")
    if dry_run:
        return len(fails)

    items_file = d["items_file"]
    items = [it for it in apply_video_root(load_items(items_file), video_root) if it.id in set(fails)]
    if not items:
        print(f"    [warn] none of the failed ids found in {items_file}")
        return 0
    missing = missing_videos(items)
    if missing:
        raise SystemExit(f"{len(missing)} videos not found, e.g. {missing[0]}. Check --video-root.")

    max_frames = d.get("max_frames", 8)
    client = make_client(model, max_frames, retries=retries)
    mf = getattr(client, "max_frames", max_frames)
    new = eval_items(items, client, mf, min(parallel, len(items)), False, f"retry/{model}")
    for iid, row in new.items():
        per_item[iid] = row

    acc, n, unp, err = acc_over(per_item)
    all_items = apply_video_root(load_items(items_file), video_root)
    pg = per_game_acc(all_items, per_item)
    d["main"] = {"full_acc": acc, "n": n, "unparsed": unp, "errors": err}
    d["per_game"] = {g: {"acc": a[0], "n": a[1], "unparsed": a[2], "errors": a[3]}
                     for g, a in sorted(pg.items())}
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

    remain = len(_failed_ids(per_item, include_unparsed))
    print(f"    done — acc={acc:.3f} n={n} unparsed={unp} errors={err}  ({remain} still failing)")
    return len(fails)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--task", default="", help="task stem to glob (e.g. t1_main); empty = all")
    ap.add_argument("--result", default="", help="single result json path (overrides --task)")
    ap.add_argument("--video-root", default="",
                    help="directory that contains videos/, joined to relative item paths")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--include_unparsed", action="store_true",
                    help="also retry unparsed (pred=None) items, not just API errors")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.result:
        paths = [Path(args.result)]
    else:
        pat = f"{args.task}_*.json" if args.task else "*.json"
        paths = [Path(p) for p in sorted(glob.glob(str(Path(args.results_dir) / pat)))
                 if not Path(p).name.startswith("summary_")]

    grand = 0
    for p in paths:
        grand += retry_file(p, args.parallel, args.retries, args.include_unparsed,
                            args.dry_run, args.video_root)
    print(f"\n{'[dry-run] ' if args.dry_run else ''}total items retried: {grand}")


if __name__ == "__main__":
    main()

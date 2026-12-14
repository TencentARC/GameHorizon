"""Aggregate eval result JSONs into a leaderboard (recomputed from per_item).

Recounts acc / unparsed / errors from each model's per_item (the source of
truth), applies the leaderboard rule (API errors excluded from denominator;
unparsed = wrong), ranks models, and writes a markdown table with an optional
per-game breakdown.

Two ways to pick the rows. Without ``--manifest`` it globs the results dir,
which only sees the flat top-level files. With ``--manifest`` each row names
exactly one result file, so variants of the same model id (glm-5v-turbo with
and without reasoning) and results that live in a subdirectory can both be
addressed, and partial or smoke-test files can never sneak in.

Usage:
  PYTHONPATH=. python gamehorizon_bench/aggregate.py --task t1_main \
      --results_dir gamehorizon_bench/eval_results
  PYTHONPATH=. python gamehorizon_bench/aggregate.py --task all \
      --manifest gamehorizon_bench/eval_results/leaderboard_manifest.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Sequence

TASKS = ("t1_main", "t2_main", "t3_main")


def recount(per_item: Dict[str, dict]) -> tuple:
    scored = [r for r in per_item.values() if r.get("ok")]
    correct = sum(1 for r in scored if r.get("correct"))
    unparsed = sum(1 for r in scored if r.get("pred") is None)
    errors = sum(1 for r in per_item.values() if not r.get("ok"))
    n = len(scored)
    return (correct / n if n else 0.0), len(per_item), unparsed, errors


def _row(model: str, mode: str, d: dict) -> dict:
    acc, n, unp, err = recount(d.get("per_item", {}))
    return {"model": model, "mode": mode, "acc": acc, "n": n, "unparsed": unp,
            "errors": err, "per_game": d.get("per_game", {})}


def rows_by_glob(rd: Path, task: str) -> List[dict]:
    rows = []
    for p in sorted(glob.glob(str(rd / f"{task}_*.json"))):
        d = json.loads(Path(p).read_text())
        if d.get("task") != task:
            continue
        rows.append(_row(d["model"], "", d))
    return rows


def rows_by_manifest(rd: Path, task: str, spec: Sequence[dict]) -> List[dict]:
    rows = []
    for r in spec:
        p = rd / r.get("dir", ".") / f"{task}_{r['stem']}.json"
        d = json.loads(p.read_text())
        if d.get("task") != task:
            raise ValueError(f"{p} holds task {d.get('task')!r}, expected {task!r}")
        rows.append(_row(r["display"], r.get("mode", ""), d))
    return rows


def ranks_of(vals: Sequence[float]) -> List[int]:
    """Competition ranking, 1 = highest, ties share a rank."""
    return [sum(1 for o in vals if o > v + 1e-12) + 1 for v in vals]


def task_table(task: str, rows: List[dict], per_game: bool) -> str:
    rows = sorted(rows, key=lambda r: r["acc"], reverse=True)
    show_mode = any(r["mode"] for r in rows)
    head = ["rank", "model"] + (["mode"] if show_mode else []) + ["acc", "unparsed", "API error"]
    lines = [f"# {task} leaderboard  (api-excluded, unparsed=wrong)", "",
             f"- models: {len(rows)}  |  items: {rows[0]['n']}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tot_unp = tot_err = tot_n = 0
    for rank, r in zip(ranks_of([r["acc"] for r in rows]), rows):
        cells = [str(rank), r["model"]] + ([r["mode"]] if show_mode else [])
        cells += [f"{r['acc']*100:.1f}%", f"{r['unparsed']}/{r['n']}", f"{r['errors']}/{r['n']}"]
        lines.append("| " + " | ".join(cells) + " |")
        tot_unp += r["unparsed"]; tot_err += r["errors"]; tot_n += r["n"]
    mean = sum(r["acc"] for r in rows) / len(rows)
    tail = ["—", "**Overall (mean)**"] + ([""] if show_mode else [])
    tail += [f"**{mean*100:.1f}%**", f"{tot_unp}/{tot_n}", f"{tot_err}/{tot_n}"]
    lines.append("| " + " | ".join(tail) + " |")

    if per_game:
        games = sorted({g for r in rows for g in r["per_game"]})
        lines += ["", "## Per-game accuracy", "",
                  "| model | " + " | ".join(games) + " |",
                  "|---|" + "---|" * len(games)]
        for r in rows:
            cells = [f"{r['per_game'][g]['acc']*100:.0f}%" if r["per_game"].get(g) else "—"
                     for g in games]
            lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def overall_table(by_task: Dict[str, List[dict]]) -> str:
    models = [r["model"] for r in by_task[TASKS[0]]]
    idx = {t: {r["model"]: r for r in rows} for t, rows in by_task.items()}
    recs = []
    for m in models:
        rs = [idx[t][m] for t in TASKS]
        recs.append({"model": m, "mode": rs[0]["mode"],
                     "accs": [r["acc"] for r in rs],
                     "overall": sum(r["acc"] for r in rs) / len(TASKS),
                     "unparsed": sum(r["unparsed"] for r in rs),
                     "errors": sum(r["errors"] for r in rs),
                     "n": sum(r["n"] for r in rs)})
    recs.sort(key=lambda r: r["overall"], reverse=True)
    lines = ["# ARC main leaderboard  (api-excluded, unparsed=wrong)", "",
             f"- models: {len(recs)}  |  items: {recs[0]['n']} (3 x {recs[0]['n'] // 3})",
             "- Overall is the unweighted mean of the three task accuracies.",
             "- mode: how thinking was configured; 'vendor default' means no thinking"
             " or reasoning field was sent at all.", "",
             "| rank | model | mode | Task1 | Task2 | Task3 | Overall | unparsed | API error |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rank, r in zip(ranks_of([r["overall"] for r in recs]), recs):
        accs = " | ".join(f"{a*100:.1f}%" for a in r["accs"])
        lines.append(f"| {rank} | {r['model']} | {r['mode']} | {accs} | "
                     f"{r['overall']*100:.1f}% | {r['unparsed']}/{r['n']} | {r['errors']}/{r['n']} |")
    means = [sum(r["accs"][k] for r in recs) / len(recs) for k in range(len(TASKS))]
    tot_n = sum(r["n"] for r in recs)
    lines.append("| — | **Overall (mean)** |  | "
                 + " | ".join(f"**{m*100:.1f}%**" for m in means)
                 + f" | **{sum(means)/len(means)*100:.1f}%** | "
                 f"{sum(r['unparsed'] for r in recs)}/{tot_n} | "
                 f"{sum(r['errors'] for r in recs)}/{tot_n} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="task stem (e.g. t1_main), or 'all'")
    ap.add_argument("--results_dir", default="gamehorizon_bench/eval_results")
    ap.add_argument("--manifest", help="leaderboard_manifest.json; one file per row")
    ap.add_argument("--per_game", action="store_true", help="include per-game breakdown")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    spec = json.loads(Path(args.manifest).read_text())["rows"] if args.manifest else None
    tasks = list(TASKS) if args.task == "all" else [args.task]
    if args.task == "all" and not spec:
        ap.error("--task all needs --manifest")

    by_task: Dict[str, List[dict]] = {}
    for task in tasks:
        rows = rows_by_manifest(rd, task, spec) if spec else rows_by_glob(rd, task)
        if not rows:
            print(f"no result files for task '{task}' in {rd}")
            return
        by_task[task] = rows
        out = rd / f"summary_{task}.md"
        out.write_text(task_table(task, rows, args.per_game), encoding="utf-8")
        print(f"wrote {out}")

    if len(tasks) == len(TASKS):
        md = overall_table(by_task)
        out = rd / "summary_overall.md"
        out.write_text(md, encoding="utf-8")
        print(md)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

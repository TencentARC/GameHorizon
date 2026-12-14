# GameHorizon-Bench (offline)

Multiple-choice evaluation for the offline track of GameHorizon. The questions
are here. The recordings and per-frame annotations are in
[`TencentARC/GameHorizon-Data`](https://huggingface.co/datasets/TencentARC/GameHorizon-Data)
under `GameHorizon-Bench-Offline/`.

The bank has 5,750 questions: 1,000 each for the three primary tasks, plus
diagnostic variants. Each question stores a video-time span. At evaluation time
the runner samples frames from that span (8 frames in the reported results) and
asks a model to answer with a single letter. API errors are excluded from the
denominator. An unparsed answer counts as wrong.

Option order was re-randomized after the published numbers were collected, so
the correct letter is not predictable from the item's place in a scene. The
question text, the option texts, and which option is correct are unchanged.
Re-running a model can still differ from the July 2026 table, because the
underlying APIs are not deterministic.

## Run

```bash
pip install -r requirements.txt
hf download TencentARC/GameHorizon-Data --repo-type dataset \
  --include 'GameHorizon-Bench-Offline/videos/**' --local-dir ./data

export OPENAI_BASE_URL=https://your-endpoint/v1
export OPENAI_API_KEY=...
PYTHONPATH=. python run_eval.py \
  --items items/t1_main_items.jsonl \
  --video-root ./data/GameHorizon-Bench-Offline \
  --models your-model --max_frames 8 --parallel 16 \
  --out_dir results
```

`--video-root` is the directory that contains `videos/`. Item paths look like
`videos/<Game>/<recording>.mkv`.

Failed requests (`ok=false`) can be retried and merged back:

```bash
PYTHONPATH=. python retry_eval_errors.py \
  --results_dir results --video-root ./data/GameHorizon-Bench-Offline
```

`aggregate.py` turns a directory of result JSON files into a markdown table.

## Rebuild the questions

`build_items.py` and `build_variants.py` regenerate the bank from per-frame
annotations. They need the annotation index, keybind maps, and an
OpenAI-compatible model for the generated distractors.

```bash
export GAMEHORIZON_ANNOTATION_ROOT=/path/to/annotations
export GAMEHORIZON_KEYBIND_DIR=/path/to/keybinds
export OPENAI_BASE_URL=... OPENAI_API_KEY=...
PYTHONPATH=. python build_items.py --task t1 --total 1000
```

The released `items/` are the frozen bank. Rebuilding is not required to evaluate.

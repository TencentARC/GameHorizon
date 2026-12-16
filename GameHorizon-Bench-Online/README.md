# GameHorizon Bench (Online)

The Minecraft online benchmark in [GameHorizon Suite](https://github.com/TencentARC/GameHorizon) evaluates vision-language agents on **20 full tasks** and **62 independently runnable subtasks**. The 10 causal tasks require objectives in order. The 10 thematic tasks allow objectives in any order. Minecraft state and action traces determine objective success.

- `full` runs all objectives in a single persistent world per task.
- `isolated` resets the world for each subtask and reconstructs the expected state from earlier subtasks.
- `both` runs both tracks. With `--task all`, it runs 82 episodes.

## Quick start

Check the packaged tasks with Python 3.10. Offline checks need no Minecraft runtime, display, or model service.

```sh
python -m pip install .
gamehorizon-online list
gamehorizon-online validate
```

For live runs, follow the [Linux simulator setup](docs/SIMULATOR.md) and configure a vision-capable model endpoint. Set `VLM_MODEL` to the model ID exposed by your provider.

```sh
export VLM_BASE_URL='https://your-provider.example/v1'
export VLM_API_KEY='your-key'
export VLM_MODEL='your-vision-model-id'

# Two steps per subtask for a runtime check
xvfb-run -a -s '-screen 0 1280x720x24 +extension GLX' \
  gamehorizon-online run --task ins_plan_test_0029 --mode full \
  --max-steps 2 --output-dir output/smoke

# Full benchmark with two local workers and their own displays
gamehorizon-online run-parallel --task all --mode both --output-dir output/benchmark
```

Set `VLM_API_FORMAT` to `openai` for Chat Completions, `responses` for streamed Responses, or `gemini` for native GenerateContent. The default `auto` recognizes GenerateContent URLs and Gemini API paths, and uses Chat Completions otherwise.

Add `--resume` to the same run command to reuse completed episodes. Parallel runs accept `--workers` (1–10), `--display-start` and `--port-start`. Press Ctrl+C to stop a foreground run and use `run_state.json` to check its status.

## Results

Each output directory contains `summary.{json,csv,md}`. Scene directories contain objective evidence, model and action traces, and raw and annotated videos. Parallel runs also write progress snapshots and worker logs.

**Execution completed** means the episode produced its evidence and required artifacts without an execution error. **Objective passed** means the game-state predicates were satisfied. Reports distinguish full-task and isolated-subtask results and break them down by relation type.

# Frozen R6 evaluation protocol

- The suite ships 20 compositions and 62 isolated cases with checksummed definitions. The R6 system prompt SHA-256 is `51507a299b101996759b15783156308f27357606837890ccd56d167440d3824c`.
- The controller sees one action opportunity at a time, a two-frame history, a trusted scheduler ledger, and untrusted `hybrid_v1` working and effect memory. Level-2 text is excluded. A step permits at most one same-frame semantic repair. Interactions can insert neutral release frames.
- Requests use temperature 0.2 and a token limit of 2048, with a 120-second timeout and up to five transport retries. The model service may report different effective parameters, which are recorded when available.
- Each reset reapplies seed 19961103. Observations and video are 640 × 360, with video at 20 FPS. Scene checks compare two resets and verify initial state and negative objective evidence.
- The default budget is 400 steps per isolated subtask and per causal stage. Full tasks have a total budget of 400 times their subtask count. Thematic tasks share that total across their objectives without stage boundaries. Other budgets are marked as non-frozen.
- Causal stages advance sequentially without resetting the world. Thematic objectives can complete in any order and the agent receives the complete Level-1 instruction set. Each isolated subtask starts from a hard reset and canonical success-state commands for earlier subtasks.
- Objective success is evaluated by deterministic trajectory predicates. Average progress is the average fraction of completed objectives per episode. Resume reuses episodes with objective evidence, both videos, and a step trace, even when an objective was not passed.

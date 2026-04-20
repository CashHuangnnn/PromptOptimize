# Why Not Text Lab

Standalone experiment code for the paper idea:

`Why Must Prompt Optimization Be Text?`

This package combines two ideas adapted from the neighboring projects:

- `ORBIT-E014`: rollout-derived success/failure difference vectors and activation steering.
- `MistakeNotebookLearning-main`: subject-conditioned memory, textual mistake notes, and conservative batch-level updates.

The new code lives entirely in this directory and does not modify either upstream folder.

## What This Implements

- `no_adaptation`: base model without prompt or latent memory.
- `text_only`: MNL-style textual mistake notes.
- `vector_only`: ORBIT-style subject-specific latent steering vectors.
- `hybrid`: textual notes plus latent steering vectors.

It also includes:

- batch-level accept/reject updates
- subject-conditioned retrieval
- rollout-based vector construction
- ablation runner
- benchmark adapters for:
  - ORBIT datasets through `ORBIT-E014/data/loader.py`
  - MNL Mind2Web resources already present in this workspace

## Layout

- `wntext_lab/`: core library
- `scripts/run_experiment.py`: run the main experiment suite
- `scripts/run_ablation.py`: run the ablation suite
- `scripts/summarize_results.py`: collect experiment JSON into a markdown table
- `configs/main_experiment.json`: default main experiment config
- `configs/ablation_suite.json`: default ablation config

## Typical Usage

```bash
cd /kpfs-llm-text/xining.huang/xining.huang/workspace/papers/why_not_text_lab

python scripts/run_experiment.py --config configs/main_experiment.json
python scripts/run_ablation.py --config configs/ablation_suite.json
python scripts/summarize_results.py --results-dir results
```

## Notes

- Default model fields are set for a local `Qwen3.5-9B`-style HuggingFace checkpoint path or name.
- The steering path is implemented locally in this package but follows ORBIT's rollout, diff-vector, and hook-based intervention logic.
- The textual memory path follows MNL's subject routing and conservative update pattern.

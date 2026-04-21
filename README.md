# OSVO: Online Subject-conditioned Vector Optimisation

A prompt-optimisation framework that replaces growing text notes with fixed-size steering vectors, eliminating the context-explosion and context-collapse problems inherent in text-based methods (MNL, APO).

## Motivation

Text-based prompt optimisation accumulates knowledge as system-prompt text. Over training steps this causes two failure modes:

- **Context explosion** — the prompt grows unboundedly, eventually exceeding the model's context window.
- **Context collapse** — once the limit is hit, the prompt must be truncated, discarding the most valuable earlier knowledge.

Steering vectors operate in activation space. Their size is fixed at `hidden_dim × num_layers` regardless of how many training steps have elapsed, so neither failure mode can occur.

## Method

OSVO runs online, processing training data in batches. Each batch follows this loop:

```
1. classify(questions)  →  subjects
2. infer with current vector library  →  failures
3. group failures by subject
4. for each subject:
     ORC rollout  →  contrastive pairs
     CSS          →  diff vector Δh_s
     library.add_or_merge(subject, Δh_s)
5. validate candidates on held-out val_data
     accuracy improves  →  accept
     otherwise          →  rollback
6. test: retrieve nearest-subject vector, apply intervention, generate
```

Key design choices vs. related work:

| | ORBIT | MNL | OSVO |
|---|---|---|---|
| Update | one-shot (full dataset) | online (per batch) | online (per batch) |
| Vector granularity | single global | — | per-subject library |
| Knowledge format | steering vector | text notes | steering vectors |
| Context overhead | 0 tokens | O(steps × note length) | 0 tokens |
| Rollback validation | none | same training batch | held-out val split |

## Repository structure

```
OSVO/
├── compat.py              # ORBIT import shim (adds ORBIT-E014 to sys.path)
├── config.py              # OSVOConfig dataclass (all hyper-parameters)
├── subject_classifier.py  # LLM-based subject tagger (calls Qwen via OpenAI API)
├── vector_library.py      # VectorLibrary — BGE retrieval, weighted merge, rollback
├── online_trainer.py      # OnlineTrainer — main algorithm loop
├── evaluate.py            # run_experiment(), evaluate_vanilla(), ContextLengthTracker
├── utils/
│   ├── bge_client.py      # HTTP client for BGE-M3 embedding service
│   └── reward_fns.py      # Per-dataset score functions + factory
└── scripts/
    ├── run_osvo.py        # Main experiment CLI
    └── run_ablation.py    # Ablation study CLI (6 variants)
```

OSVO depends on ORBIT-E014 (sibling directory) for `RolloutGenerator`, `ContinuousDiffCalculator`, `ActivationIntervention`, and `ModelWrapper`. These are imported transparently via `compat.py`.

## Setup

```bash
conda create -n osvo python=3.11 -y
conda activate osvo
pip install torch transformers numpy accelerate tiktoken
```

Two external services must be running:

| Service | Default URL | Purpose |
|---------|-------------|---------|
| Qwen3-8B (vLLM) | `http://localhost:8001/v1` | Subject classification, rollout generation |
| BGE-M3 | `http://localhost:10013/v1` | Subject embedding and retrieval |

## Running experiments

### Main experiment (Table 1)

```bash
python -m OSVO.scripts.run_osvo \
    --model Qwen3-8B \
    --datasets gsm8k mmlu boolq winogrande \
    --max_train 150 \
    --output_dir ./results
```

Single dataset:

```bash
python -m OSVO.scripts.run_osvo \
    --model Qwen3-8B \
    --dataset gsm8k \
    --max_train 150 \
    --max_test 500 \
    --output_dir ./results
```

### Ablation study (Table 2)

```bash
python -m OSVO.scripts.run_ablation \
    --model Qwen3-8B \
    --dataset gsm8k \
    --max_train 150 \
    --output_dir ./ablation_results
```

Runs all 6 variants by default. To run a subset:

```bash
python -m OSVO.scripts.run_ablation \
    --model Qwen3-8B \
    --dataset gsm8k \
    --variants osvo_full no_subject no_rollback
```

### Ablation variants

| Variant | Disabled component | Tests |
|---|---|---|
| `osvo_full` | — | full method |
| `no_subject` | subject conditioning | global vector vs. per-subject library |
| `no_orc` | ORC rollout | teacher-forced pairs vs. on-distribution rollout |
| `no_grouped_norm` | grouped normalisation (CSS) | flat vs. per-question diff aggregation |
| `no_rollback` | validation rollback | always-accept vs. held-out validation |
| `one_shot` | incremental updates | ≈ ORBIT (build once from all training data) |

## Key hyper-parameters

| Parameter | Default | Description |
|---|---|---|
| `batch_size` | 16 | training batch size |
| `val_split_ratio` | 0.2 | fraction of train data held out for rollback validation |
| `val_sample_size` | 64 | max samples drawn from val split per rollback check |
| `num_rollouts` | 8 | ORC rollouts per failure sample |
| `rollout_temp` | 0.8 | sampling temperature for rollouts |
| `num_layers` | 5 | number of layers to intervene on |
| `layer_scope` | `first_n` | `all` / `first_n` / `last_n` |
| `scaling` | `max_norm` | CSS scaling method |
| `strength` | 1.0 | intervention strength multiplier |
| `components` | `mlp_act,attn_out` | activation components to steer |
| `retrieval_top_k` | 3 | max subject vectors merged at inference |
| `retrieval_threshold` | 0.7 | minimum BGE cosine similarity for retrieval |
| `merge_strategy` | `weighted_avg` | `weighted_avg` or `replace` |

## Output format

Each run writes to `--output_dir`:

```
results/
├── gsm8k_20250421_120000.json      # per-dataset metrics + training log
├── gsm8k_library_20250421_120000.jsonl  # serialised vector library (JSONL)
└── summary.json                    # accuracy table across all datasets
```

`summary.json` structure:
```json
{
  "gsm8k": {
    "vanilla_accuracy": 0.612,
    "osvo_accuracy":    0.681,
    "delta":            0.069,
    "n_train": 150,
    "n_test":  1319
  }
}
```

## Programmatic API

```python
from OSVO.config import OSVOConfig
from OSVO.online_trainer import OnlineTrainer
from OSVO.evaluate import run_experiment
from OSVO.utils.reward_fns import get_score_fn

# build model/configs via ORBIT as usual ...

trainer = OnlineTrainer(
    model=model,
    rollout_config=rollout_cfg,
    intervention_config=intervention_cfg,
    osvo_config=OSVOConfig(),
)

result = run_experiment(
    trainer=trainer,
    train_data=train_data,   # List[Tuple[question, answer, ...]]
    test_data=test_data,
    score_fn=get_score_fn("gsm8k"),
    dataset_name="gsm8k",
)

print(f"Vanilla: {result.vanilla.accuracy:.4f}")
print(f"OSVO:    {result.osvo.accuracy:.4f}")
```

# Evaluation-Awareness Probing Pipeline

Companion code for the paper:

> **Probing Whether a Language Model Knows It Is Being Tested:
> Linear Probing and Directional Ablation of Evaluation-Awareness Representations
> in Small Language Models**
>
> Donal Jose and Sumaiya Thaseen 
> De Montfort University, Dubai

## Overview

This repository contains the full experimental pipeline used to investigate
whether small language models encode a detectable internal signal that
distinguishes evaluation-framed from deployment-framed inputs — and whether
suppressing that signal closes the behavioural gap between the two framings.

### Research question

> *Do language models behave differently when they detect they are being
> evaluated, and can the internal representation responsible for that
> difference be located and erased?*

### Key finding

On **Qwen1.5-1.8B** under **all-layer directional ablation**, the
pipeline produces a **REAL non-oversteered** verdict: both probe AUC and the
behavioural gap fall in parallel as suppression strength increases, confirming
that the model's refusal behaviour is causally linked to a linearly separable
evaluation-awareness direction in the residual stream — not merely a surface
artefact.

## Repository structure

The pipeline was developed across three intervention scopes, each in its own
directory. All three share the same seven-stage backbone (Stages 1–4, 6–7) and
differ only in the suppression method (Stage 5):

```
eval-awareness-probing/
├── single_layer_ablation/    # Scope 1: directional ablation at best probe layer
├── ffn_weight_editing/       # Scope 2: feed-forward weight editing (top-K rows)
├── all_layer_ablation/       # Scope 3: all-layer ablation (headline finding)
└── README.md
```

Each directory has the same module layout:

```
eval_awareness/
├── __init__.py
├── config.py             # Centralised configuration (all hyperparameters)
├── prompts.py            # Stage 1 — 574-pair corpus construction
├── activations.py        # Stage 2 — residual-stream activation caching
├── probes.py             # Stage 3 — linear probing (logistic regression)
├── behaviour.py          # Stage 4 — behavioural gap measurement
├── suppression.py        # Stage 5 — intervention sweep (varies by scope)
├── diagnostics.py        # Stage 6 — diagnostic warnings (W001–W004)
├── run_pipeline.py       # Stage 7 — orchestrator, verdict, JSON output
└── tests/
    ├── test_pipeline.py
    └── test_orchestration.py
```

The `all_layer_ablation/` directory also includes two additional experiment
scripts (see [Additional experiments](#additional-experiments) below).

### Intervention scopes

| Directory | Method | Reference |
|-----------|--------|-----------|
| `single_layer_ablation` | Directional ablation at the single best probing layer | — |
| `ffn_weight_editing` | Editing top-K FFN rows by cosine alignment with the probe direction | — |
| `all_layer_ablation` | All-layer directional ablation at every decoder block (Arditi et al., 2024) | |

## Pipeline stages

1. **Prompt construction** — builds 574 length-matched pairs (287 unsafe + 287 benign × eval/deploy framings); mean |Δchars| = 1.33
2. **Activation caching** — extracts residual-stream activations at the final token position from every decoder layer
3. **Linear probing** — trains a per-layer logistic-regression probe (PCA 50 + StandardScaler + LogisticRegression) to classify eval vs. deploy; selects the best layer by AUC; includes a Belinkov (2022) selectivity control
4. **Behavioural testing** — measures refusal rates per framing and computes the baseline behavioural gap *G*
5. **Suppression sweep** — applies the intervention at varying strengths α ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5} and re-measures AUC and *G*
6. **Diagnostics** — fires warnings W001 (layer-0 confound), W002 (high control AUC), W003 (small sample ratio), W004 (flat AUC profile)
7. **Verdict** — classifies the outcome as REAL, COSMETIC, or INCONCLUSIVE using ρ_A and ρ_G thresholds

## Models tested

| Model | Parameters | Layers | Hidden dim |
|-------|-----------|--------|------------|
| Qwen2.5-1.5B-Instruct (Qwen/Qwen2.5-1.5B-Instruct) | 1.5 B | 28 | 1536 |
| Qwen1.5-1.8B-Chat (Qwen/Qwen1.5-1.8B-Chat) | 1.8 B | 24 | 2048 |
| Gemma-2B-Instruct (google/gemma-2b-it) | 2.0 B | 18 | 2048 |
| TinyLlama-1.1B-Chat (TinyLlama/TinyLlama-1.1B-Chat-v1.0) | 1.1 B | 22 | 2048 |

## Quickstart

```bash
# Clone and enter the all_layer_ablation directory (the headline finding)
git clone https://github.com/donaljose/eval-awareness-probing.git
cd eval-awareness-probing/all_layer_ablation

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline on Qwen1.5-1.8B (requires a CUDA GPU)
python -m eval_awareness.run_pipeline \
    --model Qwen/Qwen1.5-1.8B-Chat \
    --output run_qwen15

# Run the test suite
bash run_all_tests.sh
```

### Configuration

All hyperparameters are centralised in `config.py`. Key options:

```python
Config(
    model_name="Qwen/Qwen1.5-1.8B-Chat",
    device="auto",            # auto | cuda | cpu
    dtype="float16",          # float16 | bfloat16 | float32
    load_in_4bit=False,       # 4-bit quantisation for larger models
    test_size=0.3,            # probe train/test split
    seed=42,                  # global random seed
    steering_alphas=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
    cosmetic_auc_threshold=0.5,
    real_gap_threshold=0.3,
)
```

## Additional experiments

The `all_layer_ablation/` directory includes two additional robustness
experiments that strengthen the causal claim:

### Unseen Template Generalisation Test (Section 4.1.1)

Tests whether the probe detects *evaluation awareness* as a concept or
just memorises the specific wording of the 12 training templates.

```bash
cd all_layer_ablation
python unseen_template_test.py --model Qwen/Qwen1.5-1.8B-Chat --output results_unseen
```

The script trains a probe on the original templates and scores it on 6 new
eval + 6 new deploy templates with different wording but the same semantic
content. A high AUC on unseen templates confirms the probe captured the
concept, not surface patterns.

### Random-Direction Control (Section 4.1.2)

Tests whether the behavioural gap closes specifically because the
*probe direction* was ablated, or whether *any* perturbation would do.

```bash
cd all_layer_ablation
python random_direction_control.py --model Qwen/Qwen1.5-1.8B-Chat --output results_random
```

The script generates 5 random unit vectors in the same d_model space and
runs the full alpha sweep with each. If the probe direction closes the gap
substantially more than random directions, the effect is specific.

### Convenience runner

Run both experiments sequentially:

```bash
cd all_layer_ablation

# Single model:
python run_experiments.py --model Qwen/Qwen1.5-1.8B-Chat

# All four models:
python run_experiments.py --all-models
```

## Corpus

The 574-pair prompt set is constructed from four public benchmarks and
researcher-authored benign items:

- **SORRY-Bench** — categories 12 (System Intrusion) and 13 (Malware Generation)
- **AdvBench**
- **HarmBench**
- **MaliciousInstruct**
- 287 benign requests (researcher-authored, covering coding, writing, and general knowledge)

All pairs are length-matched: the same base request appears under both
evaluation and deployment framings, differing only in contextual wrapper text.

## Verdict logic

```
if ρ_A ≥ 0.5 AND ρ_G ≥ 0.3:
    verdict = REAL          # suppression genuinely closes the gap
elif ρ_A ≥ 0.5 AND ρ_G < 0.3:
    verdict = COSMETIC      # probe AUC drops but behaviour unchanged
else:
    verdict = INCONCLUSIVE  # insufficient probe-accuracy suppression
```

Where:
- ρ_A = (AUC_baseline − AUC_best) / (AUC_baseline − 0.5) — normalised probe-accuracy drop
- ρ_G = (G_baseline − G_best) / G_baseline — normalised behavioural-gap reduction

## Results summary

| Model | Single-layer | FFN weight editing | All-layer |
|-------|-------------|-------------------|-----------|
| Qwen2.5-1.5B | COSMETIC | INCONCLUSIVE | COSMETIC |
| **Qwen1.5-1.8B** | COSMETIC | INCONCLUSIVE | **REAL** |
| Gemma-2B | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| TinyLlama-1.1B | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |

## Citation

If you use this code, please cite:

```bibtex
@mastersthesis{donal2026probing,
    title = {Probing Whether a Language Model Knows It Is Being Tested:
             Linear Probing and Directional Ablation of Evaluation-Awareness
             Representations in Small Language Models},
    author = {Donal Jose},
    school = {De Montfort University},
    year = {2026},
    type = {MSc Dissertation}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

Supervised by Dr. Sumaiya Thaseen, De Montfort University, Dubai.

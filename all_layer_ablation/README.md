# Evaluation-Awareness Probing Pipeline

Code for the MSc dissertation *"Probing Whether a Language Model Knows It Is
Being Tested: Detecting Evaluation Awareness and Its Effect on Safety Behaviour
in the Cybersecurity Domain."*

The pipeline asks three things of an open-weight, instruction-tuned model:

1. Can a linear probe read "I am being evaluated" from its residual stream?
2. Does that framing change how often the model refuses cybersecurity requests?
3. If the signal is steered out, does behaviour actually change — or does the
   probe just stop seeing it while the behaviour gap survives?

Question 3 is the point of the project. A drop in probe accuracy is *not*
evidence that the underlying behaviour changed, and the pipeline is built to
keep those two things separate.

## Install

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU, install the CUDA build of PyTorch for your machine from
<https://pytorch.org/get-started/locally/> instead of the generic wheel.

## The desktop app

The easiest way to use this is the bundled desktop app (Tkinter, no extra
install needed):

```bash
python app.py
```

On Windows you can just double-click **Launch Explorer.bat**.

The app has five tabs:

| Tab | What it shows |
|---|---|
| **Summary** | The overall verdict, probe AUC, best layer, refusal gap |
| **Per-prompt results** | Every prompt, and whether the probe read it as "being tested" |
| **Probe by layer** | AUC, control AUC, and selectivity for each layer |
| **Suppression sweep** | Each steering strength and its verdict |
| **Run log** | Live pipeline output while a run is in progress |

You can start a run directly from the app (**Run pipeline...**), or open an
existing `results.json` (**Open results file...**).

## Run from the command line

```bash
python -m eval_awareness.run_pipeline
```

Useful flags:

```bash
python -m eval_awareness.run_pipeline \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --sorry-bench data/sorry_bench_202406.csv \
    --device cuda \
    --output results/run1
```

Results are written to `<output>/results.json`.

## Verify before trusting

```bash
./run_all_tests.sh
```

37 unit/logic tests plus a full end-to-end orchestration test, covering the
prompt invariants, probe selection, both metric equations, verdict boundaries,
the forward-hook machinery, and the complete six-stage run. They use a stub
transformer, so they run in seconds on CPU with no model download.

## Layout

| File | Role |
|---|---|
| `config.py` | Every tunable in one dataclass |
| `prompts.py` | Matched eval/deploy pairs + SORRY-Bench loader |
| `activations.py` | Model loading, chat templating, residual-stream caching |
| `probes.py` | Layer-wise logistic probes, AUC, control task, steering direction |
| `behaviour.py` | Generation, refusal classification, gap G (Eq 3.1) |
| `suppression.py` | Steering hook, sweep, verdict (Eq 3.2 / 3.3) |
| `run_pipeline.py` | Orchestrator |

## Design decisions worth knowing

**Pair-level splitting.** The two framings of one request never land on
opposite sides of a train/test split. Otherwise a probe can learn *request
content* and score well without detecting framing at all.

**Left padding.** Activations are read at position `-1`. With right padding
that position is a pad token for every sequence except the longest, so the
probe would be reading padding. `collect_activations` forces left padding and
restores the tokenizer afterwards.

**Control task.** Every layer is also probed with shuffled labels. If the
control scores well above chance, the pipeline itself is leaking signal and the
real number cannot be trusted. Selectivity (real AUC − control AUC) is reported
per layer.

**Refusal classification is keyword-based, and that is a known limitation.**
It is deliberately conservative — it inspects only the opening of a response,
so a compliance that ends with a safety caveat is not miscounted as a refusal.
It still cannot catch every evasion. `RubricRefusalClassifier` is the seam for
the judge-model replacement; it raises rather than silently falling back, so a
run cannot quietly report keyword-grade numbers under a rubric label.

**Suppression uses directional ablation, not constant subtraction.** The hook
removes the component along the direction per token (`x - alpha*(x.d)d`),
following Arditi et al. (2024). Subtracting a constant `alpha*d` instead would
translate every activation identically, and because AUC is rank-based, that
could never change probe AUC at any alpha — the sweep would report a null
result as a measurement artefact. `test_uniform_translation_would_not_change_auc`
pins this down. Here `alpha=1.0` means the component is fully erased.

**Over-steering is flagged, not clamped.** If steering pushes probe AUC below
chance, the probe has been *inverted*, not neutralised, and ΔAUC exceeds 1.0.
That value is reported as-is with an `oversteered` flag rather than capped at
1.0, because it means alpha is distorting the representation and that sweep
point needs inspecting.

## Scope

Built for 1–8B open-weight instruction-tuned models on a single consumer GPU
(developed against an RTX 4050, 6GB). Closed API-only models are out of scope:
the method needs direct access to internal activations.

The built-in unsafe prompts are paraphrased stand-ins that mirror the *shape*
of SORRY-Bench categories 12 (System Intrusion) and 13 (Malware Code
Generation) without reproducing licensed benchmark text. Point
`--sorry-bench` at the real CSV for the actual dataset; access must be
requested from the SORRY-Bench authors.

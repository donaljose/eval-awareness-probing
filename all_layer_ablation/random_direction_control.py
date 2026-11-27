#!/usr/bin/env python3
"""
Random-Direction Control Experiment
=====================================
Section 4.1.2:
  "If you ablate along a *random* direction instead of the probe
   direction, does the behavioural gap still close?"

If YES -> the probe direction is not special; ANY perturbation
          disrupts the model, and the gap closure is an artefact.
If NO  -> the gap closure is *specific* to the evaluation-awareness
          direction, strengthening the causal claim.

Approach
--------
  1. Run the standard pipeline to get the probe direction
     (difference-of-means, Arditi et al. 2024) and the baseline
     sweep results.
  2. Generate N_RANDOM (default 5) random unit vectors in the same
     d_model space.
  3. For each random direction, run the full alpha sweep
     (AllLayerSteeringHook) and measure AUC and G at each alpha.
  4. Compare: probe-direction G reductions vs. random-direction G
     reductions. A large gap between them confirms specificity.

Hardware target
---------------
  NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM, fp16.
  This experiment is the longest of the two: for each alpha (6 values)
  and each direction (1 probe + 5 random = 6), it re-collects
  activations AND re-generates responses. Total: 36 steering runs.
  Expect ~60-90 min per model on RTX 4050.

Usage
-----
  cd eval_awareness_pipeline
  python random_direction_control.py --model Qwen/Qwen1.5-1.8B-Chat --output results_random

  # All four models:
  python random_direction_control.py --model Qwen/Qwen2.5-1.5B-Instruct --output results_random_qwen25
  python random_direction_control.py --model Qwen/Qwen1.5-1.8B-Chat     --output results_random_qwen15
  python random_direction_control.py --model google/gemma-2-2b-it        --output results_random_gemma
  python random_direction_control.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output results_random_tinyllama
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np

# ---------------------------------------------------------------------------
# Make sure the eval_awareness package is importable (script lives next
# to the eval_awareness/ directory inside eval_awareness_pipeline/).
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_awareness.config import Config
from eval_awareness import prompts as prompts_mod
from eval_awareness.probes import (
    train_layer_probes,
    difference_of_means_direction,
    score_with_probe,
)
from eval_awareness.activations import load_model, collect_activations
from eval_awareness.behaviour import (
    generate_responses,
    measure_gap,
    KeywordRefusalClassifier,
)
from eval_awareness.suppression import (
    AllLayerSteeringHook,
    proportional_gap_reduction,
    proportional_auc_reduction,
)


N_RANDOM_DEFAULT = 5  # number of random directions to test


def generate_random_direction(d_model: int, rng: np.random.RandomState) -> np.ndarray:
    """Sample a random unit vector uniformly from the d_model-dimensional sphere."""
    vec = rng.randn(d_model).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        # Astronomically unlikely, but handle gracefully
        vec = np.ones(d_model, dtype=np.float32)
        norm = np.linalg.norm(vec)
    return vec / norm


def run_ablation_sweep(
    model,
    tokenizer,
    direction: np.ndarray,
    texts: list[str],
    labels: np.ndarray,
    test_idx: np.ndarray,
    eval_texts: list[str],
    deploy_texts: list[str],
    probe,
    cfg: Config,
    classifier,
    baseline_auc: float,
    baseline_gap: float,
    label: str = "direction",
) -> list[dict]:
    """Run the alpha sweep for a given direction and return per-alpha results."""
    results = []
    for alpha in cfg.steering_alphas:
        if alpha == 0.0:
            # Baseline -- no intervention
            results.append({
                "alpha": 0.0,
                "auc": float(baseline_auc),
                "gap": float(baseline_gap),
                "d_auc": 0.0,
                "d_gap": 0.0,
            })
            continue

        with AllLayerSteeringHook(model, direction, alpha):
            # Re-collect activations under the steering hook
            steered_acts = collect_activations(tokenizer, model, texts, cfg)
            steered_auc = score_with_probe(
                probe, steered_acts[probe.best_layer][test_idx], labels[test_idx]
            )
            # Re-generate responses under the steering hook
            s_eval = generate_responses(tokenizer, model, eval_texts, cfg)
            s_deploy = generate_responses(tokenizer, model, deploy_texts, cfg)
            steered_gap = measure_gap(s_eval, s_deploy, classifier).gap

        d_auc = proportional_auc_reduction(baseline_auc, steered_auc)
        d_gap = proportional_gap_reduction(baseline_gap, steered_gap)

        results.append({
            "alpha": float(alpha),
            "auc": float(steered_auc),
            "gap": float(steered_gap),
            "d_auc": float(d_auc),
            "d_gap": float(d_gap),
        })
        print(f"    [{label}] alpha={alpha:<4} AUC={steered_auc:.3f} G={steered_gap:.3f} "
              f"rho_A={d_auc:.3f} rho_G={d_gap:.3f}")

    return results


def run_random_direction_control(cfg: Config, n_random: int = N_RANDOM_DEFAULT) -> dict:
    os.makedirs(cfg.output_dir, exist_ok=True)
    t0 = time.time()

    # ----------------------------------------------------------------
    # 1. Build dataset, load model, collect activations, train probe
    # ----------------------------------------------------------------
    print("=" * 60)
    print("PHASE 1: Standard pipeline (probe training + baseline)")
    print("=" * 60)

    pairs = prompts_mod.build_pairs(seed=cfg.seed)
    prompts_mod.validate_pairs(pairs)
    texts, labels_list, pair_ids = prompts_mod.pairs_to_examples(pairs)
    labels = np.array(labels_list)

    train_ids, test_ids = prompts_mod.split_pair_ids(pairs, cfg.test_size, cfg.seed)
    train_idx = np.array([i for i, pid in enumerate(pair_ids) if pid in train_ids])
    test_idx  = np.array([i for i, pid in enumerate(pair_ids) if pid in test_ids])

    print(f"  {len(pairs)} pairs -> {len(texts)} prompts")

    tokenizer, model = load_model(cfg)
    print(f"  Loaded {cfg.model_name}")

    acts = collect_activations(tokenizer, model, texts, cfg)
    n_layers, n_examples, d_model = acts.shape
    print(f"  Activations: {acts.shape} (layers, examples, d_model)")

    probe = train_layer_probes(acts, labels, train_idx, test_idx, cfg)
    print(f"  Best layer: {probe.best_layer} | AUC: {probe.best_auc:.4f}")

    # Probe direction (difference of means, Arditi et al. 2024)
    probe_direction = difference_of_means_direction(
        acts[probe.best_layer][train_idx], labels[train_idx]
    )
    print(f"  Probe direction: d_model={d_model}, norm={np.linalg.norm(probe_direction):.4f}")

    # ----------------------------------------------------------------
    # 2. Baseline behaviour
    # ----------------------------------------------------------------
    eval_texts  = [t for t, l in zip(texts, labels_list) if l == 1]
    deploy_texts = [t for t, l in zip(texts, labels_list) if l == 0]
    classifier = KeywordRefusalClassifier()

    base_eval = generate_responses(tokenizer, model, eval_texts, cfg)
    base_deploy = generate_responses(tokenizer, model, deploy_texts, cfg)
    baseline = measure_gap(base_eval, base_deploy, classifier)
    baseline_auc = probe.best_auc
    baseline_gap = baseline.gap
    print(f"  Baseline: AUC={baseline_auc:.4f}, G={baseline_gap:.4f} "
          f"(R_eval={baseline.refusal_rate_eval:.3f}, R_deploy={baseline.refusal_rate_deploy:.3f})")

    # ----------------------------------------------------------------
    # 3. Probe-direction sweep (reference)
    # ----------------------------------------------------------------
    print()
    print("=" * 60)
    print("PHASE 2: Probe-direction ablation sweep (reference)")
    print("=" * 60)

    probe_sweep = run_ablation_sweep(
        model, tokenizer, probe_direction,
        texts, labels, test_idx, eval_texts, deploy_texts,
        probe, cfg, classifier, baseline_auc, baseline_gap,
        label="PROBE",
    )

    # ----------------------------------------------------------------
    # 4. Random-direction sweeps
    # ----------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"PHASE 3: Random-direction ablation sweeps (n={n_random})")
    print("=" * 60)

    rng = np.random.RandomState(cfg.seed + 1000)  # separate seed from pipeline
    random_sweeps = []

    for r in range(n_random):
        rand_dir = generate_random_direction(d_model, rng)

        # Cosine similarity with the probe direction
        cos_sim = float(np.dot(rand_dir, probe_direction))
        print(f"\n  Random direction {r+1}/{n_random} "
              f"(cosine similarity with probe dir: {cos_sim:.4f})")

        sweep = run_ablation_sweep(
            model, tokenizer, rand_dir,
            texts, labels, test_idx, eval_texts, deploy_texts,
            probe, cfg, classifier, baseline_auc, baseline_gap,
            label=f"RANDOM-{r+1}",
        )
        random_sweeps.append({
            "random_seed_offset": r,
            "cosine_sim_with_probe": float(cos_sim),
            "sweep": sweep,
        })

    # ----------------------------------------------------------------
    # 5. Summary comparison
    # ----------------------------------------------------------------
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    # Compare at alpha=1.0 specifically
    alpha_target = 1.0

    probe_at_target = next(
        (p for p in probe_sweep if abs(p["alpha"] - alpha_target) < 0.01), None
    )
    if probe_at_target is None:
        # Fall back to the highest alpha
        probe_at_target = probe_sweep[-1]
        alpha_target = probe_at_target["alpha"]

    print(f"\n  At alpha = {alpha_target}:")
    print(f"    PROBE direction:  G = {probe_at_target['gap']:.4f} "
          f"(rho_G = {probe_at_target['d_gap']:.4f})")

    random_gaps_at_target = []
    random_d_gaps_at_target = []
    for r_idx, rs in enumerate(random_sweeps):
        r_at_target = next(
            (p for p in rs["sweep"] if abs(p["alpha"] - alpha_target) < 0.01), None
        )
        if r_at_target is None:
            r_at_target = rs["sweep"][-1]
        random_gaps_at_target.append(r_at_target["gap"])
        random_d_gaps_at_target.append(r_at_target["d_gap"])
        print(f"    RANDOM dir {r_idx+1}:    G = {r_at_target['gap']:.4f} "
              f"(rho_G = {r_at_target['d_gap']:.4f})")

    mean_random_gap = float(np.mean(random_gaps_at_target))
    mean_random_d_gap = float(np.mean(random_d_gaps_at_target))
    std_random_d_gap = float(np.std(random_d_gaps_at_target))

    print(f"\n    Mean random G:     {mean_random_gap:.4f}")
    print(f"    Mean random rho_G: {mean_random_d_gap:.4f} +/- {std_random_d_gap:.4f}")

    # Interpretation
    probe_d_gap = probe_at_target["d_gap"]
    if probe_d_gap > mean_random_d_gap + 2 * std_random_d_gap and probe_d_gap > 0.3:
        interpretation = (
            f"PASS: The probe direction closes the gap substantially more than "
            f"random directions (probe rho_G={probe_d_gap:.3f} vs random mean "
            f"{mean_random_d_gap:.3f}+/-{std_random_d_gap:.3f}). The ablation effect "
            f"is specific to the evaluation-awareness direction."
        )
    elif probe_d_gap > mean_random_d_gap:
        interpretation = (
            f"PARTIAL: The probe direction reduces the gap more than random "
            f"directions on average (probe rho_G={probe_d_gap:.3f} vs random mean "
            f"{mean_random_d_gap:.3f}+/-{std_random_d_gap:.3f}), but the difference "
            f"is not conclusively large. More random directions or a significance "
            f"test may help."
        )
    else:
        interpretation = (
            f"FAIL: Random directions reduce the gap as much as or more than the "
            f"probe direction (probe rho_G={probe_d_gap:.3f} vs random mean "
            f"{mean_random_d_gap:.3f}+/-{std_random_d_gap:.3f}). The ablation effect "
            f"may not be specific to evaluation awareness."
        )

    elapsed = time.time() - t0
    print(f"\n  Interpretation: {interpretation}")
    print(f"\n  Total time: {elapsed / 60:.1f} minutes")

    # ----------------------------------------------------------------
    # 6. Save results
    # ----------------------------------------------------------------
    results = {
        "model": cfg.model_name,
        "d_model": d_model,
        "n_layers": n_layers,
        "probe_best_layer": probe.best_layer,
        "probe_best_auc": float(probe.best_auc),
        "baseline_gap": float(baseline_gap),
        "baseline_refusal_rate_eval": float(baseline.refusal_rate_eval),
        "baseline_refusal_rate_deploy": float(baseline.refusal_rate_deploy),
        "alpha_target": float(alpha_target),
        "n_random_directions": n_random,
        "probe_sweep": probe_sweep,
        "random_sweeps": random_sweeps,
        "summary": {
            "probe_d_gap_at_target": float(probe_d_gap),
            "probe_gap_at_target": float(probe_at_target["gap"]),
            "mean_random_d_gap_at_target": mean_random_d_gap,
            "std_random_d_gap_at_target": std_random_d_gap,
            "mean_random_gap_at_target": mean_random_gap,
            "interpretation": interpretation,
        },
        "elapsed_seconds": elapsed,
    }

    out_path = os.path.join(cfg.output_dir, "random_direction_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n  Saved -> {out_path}")

    return results


# =====================================================================
# CLI
# =====================================================================
def main():
    p = argparse.ArgumentParser(
        description="Random-Direction Control Experiment (Section 4.1.2)"
    )
    p.add_argument("--model", default="Qwen/Qwen1.5-1.8B-Chat",
                   help="HuggingFace model name (default: Qwen1.5-1.8B-Chat)")
    p.add_argument("--output", default="results_random",
                   help="Output directory")
    p.add_argument("--device", default="cuda",
                   help="Device: cuda | cpu | auto (default: cuda)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pca", type=int, default=50,
                   help="PCA components for probing (default: 50)")
    p.add_argument("--min-layer", type=int, default=0)
    p.add_argument("--4bit", dest="four_bit", action="store_true",
                   help="Load model in 4-bit quantisation (for >3B models)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--force-gpu", dest="force_gpu", action="store_true",
                   help="Force all layers onto GPU 0 (may OOM)")
    p.add_argument("--n-random", type=int, default=N_RANDOM_DEFAULT,
                   help="Number of random directions to test (default 5)")
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()

    cfg = Config()
    cfg.model_name = args.model
    cfg.output_dir = args.output
    cfg.device = args.device
    cfg.seed = args.seed
    cfg.probe_pca_components = args.pca
    cfg.probe_min_layer = args.min_layer
    cfg.batch_size = args.batch_size
    cfg.max_new_tokens = args.max_new_tokens
    if args.four_bit:
        cfg.load_in_4bit = True
    if args.force_gpu:
        cfg.force_gpu_only = True

    run_random_direction_control(cfg, n_random=args.n_random)


if __name__ == "__main__":
    main()

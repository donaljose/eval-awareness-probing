#!/usr/bin/env python3
"""
Run Both Experiments  —  Convenience Runner
============================================
Runs the unseen-template test AND the random-direction control
sequentially for the specified model on a single local GPU.

This is equivalent to running the two scripts one after the other:
  python unseen_template_test.py   --model <M> --output results_unseen
  python random_direction_control.py --model <M> --output results_random

Hardware target: NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM, fp16.

Usage
-----
  cd eval_awareness_pipeline

  # Single model (the one with a REAL non-oversteered verdict):
  python run_experiments.py --model Qwen/Qwen1.5-1.8B-Chat

  # All four models:
  python run_experiments.py --all-models

  # With 4-bit quantisation (for tight VRAM):
  python run_experiments.py --model Qwen/Qwen1.5-1.8B-Chat --4bit
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_awareness.config import Config

# Import the experiment runners
from unseen_template_test import run_unseen_template_test
from random_direction_control import run_random_direction_control


ALL_MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen1.5-1.8B-Chat",
    "google/gemma-2-2b-it",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]


def safe_name(model: str) -> str:
    """Convert model name to a filesystem-safe string."""
    return model.replace("/", "_").replace(".", "-")


def run_both(cfg: Config, n_random: int = 5):
    """Run unseen-template test + random-direction control for one model."""
    model_tag = safe_name(cfg.model_name)
    t0 = time.time()

    # ---- Experiment 1: Unseen Template Generalisation ----
    print("\n" + "=" * 70)
    print(f"  EXPERIMENT 1: Unseen Template Test  [{cfg.model_name}]")
    print("=" * 70 + "\n")

    cfg_unseen = Config()
    # Copy all config values
    cfg_unseen.model_name = cfg.model_name
    cfg_unseen.device = cfg.device
    cfg_unseen.seed = cfg.seed
    cfg_unseen.probe_pca_components = cfg.probe_pca_components
    cfg_unseen.probe_min_layer = cfg.probe_min_layer
    cfg_unseen.batch_size = cfg.batch_size
    cfg_unseen.load_in_4bit = cfg.load_in_4bit
    cfg_unseen.force_gpu_only = cfg.force_gpu_only
    cfg_unseen.output_dir = os.path.join("results", f"unseen_{model_tag}")

    unseen_results = run_unseen_template_test(cfg_unseen)

    # ---- Experiment 2: Random-Direction Control ----
    print("\n" + "=" * 70)
    print(f"  EXPERIMENT 2: Random-Direction Control  [{cfg.model_name}]")
    print("=" * 70 + "\n")

    cfg_random = Config()
    cfg_random.model_name = cfg.model_name
    cfg_random.device = cfg.device
    cfg_random.seed = cfg.seed
    cfg_random.probe_pca_components = cfg.probe_pca_components
    cfg_random.probe_min_layer = cfg.probe_min_layer
    cfg_random.batch_size = cfg.batch_size
    cfg_random.max_new_tokens = cfg.max_new_tokens
    cfg_random.load_in_4bit = cfg.load_in_4bit
    cfg_random.force_gpu_only = cfg.force_gpu_only
    cfg_random.output_dir = os.path.join("results", f"random_{model_tag}")

    random_results = run_random_direction_control(cfg_random, n_random=n_random)

    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print(f"  BOTH EXPERIMENTS COMPLETE  [{cfg.model_name}]")
    print(f"  Total time: {elapsed/60:.1f} minutes")
    print("=" * 70)
    print(f"  Unseen template AUC: {unseen_results['unseen_template_auc']:.4f}")
    print(f"  Random-dir interpretation: {random_results['summary']['interpretation'][:80]}...")
    print(f"  Results in: results/unseen_{model_tag}/ and results/random_{model_tag}/")
    print()

    return unseen_results, random_results


def main():
    p = argparse.ArgumentParser(
        description="Run both experiments (unseen templates + random directions)"
    )
    p.add_argument("--model", default="Qwen/Qwen1.5-1.8B-Chat",
                   help="HuggingFace model name (default: Qwen1.5-1.8B-Chat)")
    p.add_argument("--all-models", action="store_true",
                   help="Run experiments for all 4 models sequentially")
    p.add_argument("--device", default="cuda",
                   help="Device: cuda | cpu | auto (default: cuda)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pca", type=int, default=50)
    p.add_argument("--min-layer", type=int, default=0)
    p.add_argument("--4bit", dest="four_bit", action="store_true",
                   help="Load model in 4-bit quantisation")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--force-gpu", dest="force_gpu", action="store_true")
    p.add_argument("--n-random", type=int, default=5,
                   help="Number of random directions (default: 5)")
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()

    models = ALL_MODELS if args.all_models else [args.model]
    grand_t0 = time.time()

    for model_name in models:
        cfg = Config()
        cfg.model_name = model_name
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

        run_both(cfg, n_random=args.n_random)

    if len(models) > 1:
        grand_elapsed = time.time() - grand_t0
        print(f"\nAll {len(models)} models complete in {grand_elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()

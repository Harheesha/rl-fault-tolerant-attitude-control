"""
Runs the FULL experimental matrix.

Specialist matrix (original, unchanged): 2 algorithms x 4 fault scenarios
x 4 seeds = 32 runs. Each policy only ever sees one fault type.

Generalist matrix (new, --include_generalist): 2 algorithms x 4 seeds = 8
additional runs, each trained on the mixed-fault distribution (a random
fault sampled every episode reset from the same 4 trainable types).
These generalist policies are REQUIRED for the stuck_actuator zero-shot
generalization test in scripts/evaluate.py to mean anything -- evaluating
a fault-specific specialist on an unseen fault answers a different,
weaker question (interpolation, not generalization).

Run from RL-control/ with:
    python scripts/run_campaign.py --include_generalist
(Intended for the OpenToken instance -- on a laptop, use --quick_test first!)
"""
import sys
import os
import time
import argparse
import csv

sys.path.insert(0, os.path.dirname(__file__))
from train_single_run import train_one, FAULT_SCENARIOS, ALGO_CLASSES

SEEDS = [0, 1, 2, 3]


def run_campaign(n_envs=4, total_steps=1_500_000, out_dir="runs",
                  log_csv="campaign_log.csv", include_generalist=False,
                  include_health_flags=True):
    combos = [
        (algo, fault, seed)
        for algo in ALGO_CLASSES.keys()
        for fault in FAULT_SCENARIOS.keys()
        for seed in SEEDS
    ]
    if include_generalist:
        combos += [
            (algo, "mixed", seed)
            for algo in ALGO_CLASSES.keys()
            for seed in SEEDS
        ]

    print(f"Total runs queued: {len(combos)} "
          f"({len(ALGO_CLASSES)} algos x "
          f"{len(FAULT_SCENARIOS) + (1 if include_generalist else 0)} fault configs x "
          f"{len(SEEDS)} seeds)\n")

    results = []
    campaign_start = time.time()

    for i, (algo, fault, seed) in enumerate(combos, start=1):
        print(f"--- Run {i}/{len(combos)} ---")
        run_path, elapsed = train_one(
            algo, fault, seed, n_envs=n_envs, total_steps=total_steps,
            out_dir=out_dir, include_health_flags=include_health_flags,
        )
        results.append({
            "run_index": i, "algo": algo, "fault_type": fault, "seed": seed,
            "elapsed_minutes": round(elapsed / 60, 2), "model_path": run_path,
        })
        with open(log_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    total_elapsed = time.time() - campaign_start
    print(f"\nCampaign complete: {len(combos)} runs in {total_elapsed/3600:.2f} hours.")
    print(f"Log saved to {log_csv}")
    if include_generalist:
        print("Generalist policies are tagged 'mixed' in fault_type -- "
              "run scripts/evaluate.py next to zero-shot test them (and "
              "the specialists) on the held-out stuck_actuator fault.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--out_dir", type=str, default="runs")
    parser.add_argument("--include_generalist", action="store_true",
                         help="Also train 8 mixed-fault generalist policies "
                              "(2 algos x 4 seeds) needed for the zero-shot "
                              "stuck_actuator generalization test.")
    parser.add_argument("--no_health_flags", action="store_true",
                         help="Train all policies without actuator health "
                              "flags in the observation (hidden-fault variant).")
    parser.add_argument("--quick_test", action="store_true",
                         help="Run all combos with only 2,000 steps each, "
                              "to verify the pipeline works end-to-end "
                              "before committing to the real campaign.")
    args = parser.parse_args()

    steps = 2000 if args.quick_test else args.steps
    run_campaign(n_envs=args.n_envs, total_steps=steps, out_dir=args.out_dir,
                 include_generalist=args.include_generalist,
                 include_health_flags=not args.no_health_flags)
"""
Runs the FULL experimental matrix: 2 algorithms x 4 fault scenarios x 4 seeds
= 32 total training runs, calling train_single_run.py's train_one() for each.

Run from RL-control/ with: python scripts/run_campaign.py
(Intended for the OpenToken instance -- on a laptop, use --quick_test first!)

Use --quick_test to sanity check the whole pipeline runs end-to-end with a
tiny step count before committing to the real 1.5M-step x 32-run campaign.
"""
import sys
import os
import time
import argparse
import csv

sys.path.insert(0, os.path.dirname(__file__))
from train_single_run import train_one, FAULT_SCENARIOS, ALGO_CLASSES

SEEDS = [0, 1, 2, 3]


def run_campaign(n_envs=4, total_steps=1_500_000, out_dir="runs", log_csv="campaign_log.csv"):
    combos = [
        (algo, fault, seed)
        for algo in ALGO_CLASSES.keys()
        for fault in FAULT_SCENARIOS.keys()
        for seed in SEEDS
    ]
    print(f"Total runs queued: {len(combos)}  "
          f"({len(ALGO_CLASSES)} algos x {len(FAULT_SCENARIOS)} faults x {len(SEEDS)} seeds)\n")

    results = []
    campaign_start = time.time()

    for i, (algo, fault, seed) in enumerate(combos, start=1):
        print(f"--- Run {i}/{len(combos)} ---")
        run_path, elapsed = train_one(
            algo, fault, seed, n_envs=n_envs, total_steps=total_steps, out_dir=out_dir
        )
        results.append({
            "run_index": i, "algo": algo, "fault_type": fault, "seed": seed,
            "elapsed_minutes": round(elapsed / 60, 2), "model_path": run_path,
        })
        # Write incrementally so you have a log even if the campaign gets
        # interrupted partway through (useful on a time-limited allocation).
        with open(log_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    total_elapsed = time.time() - campaign_start
    print(f"\nCampaign complete: {len(combos)} runs in {total_elapsed/3600:.2f} hours.")
    print(f"Log saved to {log_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--out_dir", type=str, default="runs")
    parser.add_argument("--quick_test", action="store_true",
                         help="Run all 32 combos with only 2,000 steps each, "
                              "to verify the pipeline works before the real campaign.")
    args = parser.parse_args()

    steps = 2000 if args.quick_test else args.steps
    run_campaign(n_envs=args.n_envs, total_steps=steps, out_dir=args.out_dir)
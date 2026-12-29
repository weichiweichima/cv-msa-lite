"""Run the full comparison and ablation matrix, skipping finished runs."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RUNS = [
    ("plain_ce", 2026),
    ("plain_ls", 2026),
    ("res_single", 2026),
    ("ms_noattn", 2026),
    ("single_attn", 2026),
    ("msa_lite", 2026),
    ("plain_ce", 2027),
    ("msa_lite", 2027),
    ("plain_ce", 2028),
    ("msa_lite", 2028),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runner = ROOT / "scripts" / "train.py"
    for model, seed in DEFAULT_RUNS:
        run_name = f"{model}_seed{seed}"
        metrics = ROOT / "experiments" / "results" / run_name / "metrics.json"
        if metrics.exists() and not args.force:
            print(f"[skip] {run_name} already finished")
            continue
        cmd = [
            sys.executable, str(runner),
            "--model", model,
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers),
            "--run-name", run_name,
        ]
        print("[run]", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()





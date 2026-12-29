"""Aggregate run metrics into CSV/JSON tables used by the paper."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"

ORDER = ["plain_ce", "plain_ls", "res_single", "single_attn", "ms_noattn", "msa_lite"]


def main() -> None:
    runs = []
    for path in sorted(RESULTS.glob("*/metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append({
            "run": data["run_name"],
            "model": data["model"],
            "seed": data["seed"],
            "parameters": data["parameters"],
            "epochs": data["epochs"],
            "best_epoch": data["best_epoch"],
            "best_val_acc": data["best_val_acc"],
            "test_accuracy": data["accuracy"],
            "precision_macro": data["precision_macro"],
            "recall_macro": data["recall_macro"],
            "f1_macro": data["f1_macro"],
            "ece": data["ece"],
            "brier": data["brier"],
            "training_seconds": data["training_seconds"],
        })
    runs.sort(key=lambda r: (ORDER.index(r["model"]), r["seed"]))
    fields = list(runs[0].keys()) if runs else []
    with open(RESULTS / "all_runs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(runs)

    groups = {}
    for model in ("plain_ce", "msa_lite"):
        members = [r for r in runs if r["model"] == model]
        groups[model] = {
            "n_seeds": len(members),
            "test_accuracy_mean": float(np.mean([m["test_accuracy"] for m in members])),
            "test_accuracy_std": float(np.std([m["test_accuracy"] for m in members], ddof=1)) if len(members) > 1 else 0.0,
            "f1_macro_mean": float(np.mean([m["f1_macro"] for m in members])),
            "ece_mean": float(np.mean([m["ece"] for m in members])),
            "brier_mean": float(np.mean([m["brier"] for m in members])),
        }
    payload = {"runs": runs, "groups": groups}
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in runs:
        print(f"{row['run']:24s} acc={row['test_accuracy']*100:5.2f} "
              f"f1={row['f1_macro']*100:5.2f} ece={row['ece']*100:4.2f} "
              f"params={row['parameters']:,}")
    if groups:
        print("\nGroup means:")
        for key, value in groups.items():
            print(key, value)


if __name__ == "__main__":
    main()


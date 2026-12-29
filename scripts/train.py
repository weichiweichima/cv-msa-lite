"""Train and evaluate one MSA-LiteNet experiment."""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CIFAR10_CLASSES, build_datasets, build_loaders
from src.engine import evaluate_named, lr_for_epoch, save_json, seed_everything, train_one_epoch
from src.models import build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="msa_lite", choices=[
        "plain_ce", "plain_ls", "res_single", "ms_noattn", "single_attn", "msa_lite", "tune_msa05"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "results"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "experiments" / "checkpoints"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    run_name = args.run_name or f"{args.model}_seed{args.seed}"
    result_dir = Path(args.output_dir) / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{run_name}.pt"

    train_set, val_set, test_set = build_datasets(args.data_root, download=True, seed=2026)
    train_loader, val_loader, test_loader = build_loaders(
        train_set, val_set, test_set, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed)
    model, spec = build_model(args.model)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=spec.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "run_name": run_name,
        "model": args.model,
        "spec": spec.__dict__,
        "parameters": count_parameters(model),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "SGD",
        "momentum": 0.9,
        "nesterov": True,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "label_smoothing": spec.label_smoothing,
        "seed": args.seed,
        "split": {"train": len(train_set), "validation": len(val_set), "test": len(test_set)},
        "augmentation": "RandomCrop(32,padding=4,reflect) + RandomHorizontalFlip(0.5)",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "amp": use_amp,
    }
    save_json(result_dir / "config.json", config)
    print(f"[{run_name}] params={config['parameters']:,} device={device} amp={use_amp}")

    history: list[dict] = []
    best_val_acc = -1.0
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        epoch_start = time.perf_counter()
        lr = lr_for_epoch(epoch, args.lr, args.epochs, args.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_metrics, _, _ = evaluate_named(
            model, val_loader, device, use_amp, CIFAR10_CLASSES)
        elapsed = time.perf_counter() - epoch_start
        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "seconds": elapsed,
        }
        history.append(row)
        improved = val_metrics["accuracy"] > best_val_acc
        if improved:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch + 1
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_acc": best_val_acc,
                "model_name": args.model,
                "config": config,
            }, checkpoint_path)
        print(f"epoch {epoch + 1:02d}/{args.epochs} lr={lr:.4f} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
              f"({'best' if improved else ''}) {elapsed:.1f}s")

    total_seconds = time.perf_counter() - started
    with open(result_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics, probabilities, labels = evaluate_named(
        model, test_loader, device, use_amp, CIFAR10_CLASSES)
    test_metrics.update({
        "run_name": run_name,
        "model": args.model,
        "parameters": config["parameters"],
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "epochs": args.epochs,
        "training_seconds": total_seconds,
        "seed": args.seed,
    })
    save_json(result_dir / "metrics.json", test_metrics)
    np.save(result_dir / "probabilities.npy", probabilities.astype(np.float32))
    np.save(result_dir / "labels.npy", labels.astype(np.int64))
    with open(result_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + CIFAR10_CLASSES)
        for name, row in zip(CIFAR10_CLASSES, test_metrics["confusion_matrix"]):
            writer.writerow([name] + row)
    with open(result_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(test_metrics["per_class"])
    print(f"[{run_name}] best_epoch={best_epoch} val_acc={best_val_acc:.4f} "
          f"test_acc={test_metrics['accuracy']:.4f} "
          f"macro_f1={test_metrics['f1_macro']:.4f} "
          f"ece={test_metrics['ece']:.4f} time={total_seconds:.1f}s")


if __name__ == "__main__":
    main()





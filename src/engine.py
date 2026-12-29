"""Training and evaluation loops."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import summarize_predictions


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def lr_for_epoch(epoch: int, base_lr: float, total_epochs: int, warmup_epochs: int) -> float:
    """Linear warmup followed by cosine decay; epoch is zero-based."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device,
                    scaler: torch.amp.GradScaler | None, use_amp: bool) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader,
                        device: torch.device, use_amp: bool = False):
    model.eval()
    all_probabilities = []
    all_labels = []
    total_loss = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        total_loss += criterion(logits.float(), labels).item()
        total += labels.size(0)
        all_probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    return (np.concatenate(all_probabilities), np.concatenate(all_labels),
            total_loss / total)


def evaluate_named(model: nn.Module, loader: DataLoader, device: torch.device,
                   use_amp: bool, class_names: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
    probabilities, labels, loss = collect_predictions(model, loader, device, use_amp)
    metrics = summarize_predictions(probabilities, labels, class_names)
    metrics["loss"] = float(loss)
    return metrics, probabilities, labels


def save_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


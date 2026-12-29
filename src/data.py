"""Dataset loading and deterministic stratified splitting for CIFAR-10."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]
CIFAR10_CLASSES_ZH = ["飞机", "汽车", "鸟", "猫", "鹿",
                      "狗", "蛙", "马", "船", "卡车"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def build_datasets(data_root: str | Path, download: bool = True,
                   val_size: int = 5000, seed: int = 2026):
    """Return train, validation and test datasets.

    The official 50,000-image training set is split into 45,000 training and
    5,000 validation images with a class-stratified deterministic partition.
    The official 10,000-image test set is kept untouched until final evaluation.
    """
    data_root = Path(data_root)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_aug = datasets.CIFAR10(data_root, train=True, download=download, transform=train_tf)
    train_clean = datasets.CIFAR10(data_root, train=True, download=False, transform=eval_tf)
    test_set = datasets.CIFAR10(data_root, train=False, download=download, transform=eval_tf)

    labels = np.asarray(train_aug.targets)
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    per_class_val = val_size // len(CIFAR10_CLASSES)
    for cls in range(len(CIFAR10_CLASSES)):
        cls_indices = np.flatnonzero(labels == cls)
        rng.shuffle(cls_indices)
        val_indices.extend(cls_indices[:per_class_val].tolist())
        train_indices.extend(cls_indices[per_class_val:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return (Subset(train_aug, train_indices),
            Subset(train_clean, val_indices),
            test_set)


def build_loaders(train_set, val_set, test_set, batch_size: int = 256,
                  num_workers: int = 0, seed: int = 2026):
    generator = torch.Generator()
    generator.manual_seed(seed)
    pin_memory = torch.cuda.is_available()
    # Only the training loader uses worker processes. Keeping validation and
    # test loading in the main process avoids excessive shared-memory use on
    # Windows workstations with a small page file.
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=generator, drop_last=True,
                              num_workers=num_workers, pin_memory=pin_memory,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=512, shuffle=False,
                            num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False,
                             num_workers=0, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader




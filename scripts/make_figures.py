"""Generate all report figures from real results and checkpoints."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.manifold import TSNE
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CIFAR10_CLASSES, MEAN, STD
from src.models import build_model
from src.visualize import GradCAM, extract_features

RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "experiments" / "figures"
CHECKPOINTS = ROOT / "experiments" / "checkpoints"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})
COLORS = {"baseline": "#4C78A8", "full": "#F58518", "accent": "#54A24B", "gray": "#777777"}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig_samples() -> None:
    data = datasets.CIFAR10(ROOT / "data", train=True, download=False)
    fig, axes = plt.subplots(5, 8, figsize=(7.2, 4.55))
    for row in range(5):
        for col in range(8):
            cls = row * 2 + (0 if col < 4 else 1)
            within = col % 4
            idx = next(i for i, target in enumerate(data.targets) if target == cls)
            images = [j for j, target in enumerate(data.targets) if target == cls][within * 37 + within]
            ax = axes[row, col]
            ax.imshow(data.data[images])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if within == 0:
                ax.set_title(CIFAR10_CLASSES[cls], fontsize=7.2, pad=2)
    fig.subplots_adjust(wspace=0.03, hspace=0.16)
    fig.savefig(FIGURES / "fig_samples.png")
    plt.close(fig)


def fig_training_curves() -> None:
    pairs = [("plain_ce_seed2026", "PlainCNN (baseline)", COLORS["baseline"]),
             ("msa_lite_seed2026", "MSA-LiteNet (ours)", COLORS["full"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    for run, label, color in pairs:
        history = pd.read_csv(RESULTS / run / "history.csv")
        axes[0].plot(history["epoch"], history["val_acc"] * 100, color=color, lw=1.8, label=f"{label} val")
        axes[0].plot(history["epoch"], history["train_acc"] * 100, color=color, lw=1.0, ls="--", alpha=0.55)
        axes[1].plot(history["epoch"], history["val_loss"], color=color, lw=1.8, label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("(a) Training and validation accuracy")
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation loss")
    axes[1].set_title("(b) Validation loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.5)
    axes[0].text(0.02, 0.04, "solid: validation; dashed: training", transform=axes[0].transAxes,
                 fontsize=6.8, color="#555555")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_training_curves.png")
    plt.close(fig)


def fig_confusion_matrix() -> None:
    result = RESULTS / "msa_lite_seed2026"
    probs = np.load(result / "probabilities.npy")
    labels = np.load(result / "labels.npy")
    preds = probs.argmax(axis=1)
    cm = np.zeros((10, 10), dtype=np.int64)
    for true, pred in zip(labels, preds):
        cm[true, pred] += 1
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = cm / np.maximum(row_sums, 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.35))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            value = normalized[i, j]
            ax.text(j, i, f"{value * 100:.0f}", ha="center", va="center",
                    fontsize=6.4, color="white" if value > 0.52 else "#222222")
    ax.set_xticks(range(10), CIFAR10_CLASSES, rotation=42, ha="right", fontsize=7.5)
    ax.set_yticks(range(10), CIFAR10_CLASSES, fontsize=7.5)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Normalized confusion matrix of MSA-LiteNet (%)", pad=8)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
    colorbar.set_label("Row-normalized proportion")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_confusion_matrix.png")
    plt.close(fig)


def fig_ablation() -> None:
    configs = [
        ("plain_ce", "PlainCNN + CE"),
        ("plain_ls", "PlainCNN + LS"),
        ("res_single", "ResNet + LS"),
        ("single_attn", "ResNet + CBAM + LS"),
        ("ms_noattn", "MS-ResNet + LS"),
        ("msa_lite", "MSA-LiteNet + LS"),
    ]
    rows = []
    for key, label in configs:
        metrics = load_json(RESULTS / f"{key}_seed2026" / "metrics.json")
        rows.append({"key": key, "label": label, "accuracy": metrics["accuracy"] * 100,
                     "f1": metrics["f1_macro"] * 100, "params": metrics["parameters"] / 1e6})
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.35), gridspec_kw={"width_ratios": [1.30, 1.0]})
    y = np.arange(len(frame))
    height = 0.36
    axes[0].barh(y - height / 2, frame["accuracy"], height, color="#4C78A8", label="Accuracy")
    axes[0].barh(y + height / 2, frame["f1"], height, color="#F58518", label="Macro-F1")
    axes[0].set_yticks(y, frame["label"], fontsize=7.3)
    axes[0].invert_yaxis()
    low = max(70, np.floor(frame[["accuracy", "f1"]].min().min() / 5) * 5 - 2)
    axes[0].set_xlim(low, 100)
    axes[0].set_xlabel("Test metric (%)")
    axes[0].set_title("(a) Accuracy and macro-F1")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)
    axes[0].grid(axis="x", alpha=0.22)
    axes[1].scatter(frame["params"], frame["accuracy"], s=55, c="#54A24B", zorder=3)
    offsets = {
        "plain_ce": (6, 6), "plain_ls": (6, -12),
        "res_single": (-76, 7), "ms_noattn": (-72, -13),
        "single_attn": (7, 7), "msa_lite": (7, -13),
    }
    for _, row in frame.iterrows():
        axes[1].annotate(row["key"], (row["params"], row["accuracy"]),
                         xytext=offsets[row["key"]], textcoords="offset points", fontsize=6.5)
    axes[1].set_xlabel("Parameters (M)")
    axes[1].set_ylabel("Test accuracy (%)")
    axes[1].set_xlim(1.072, 1.198)
    axes[1].set_ylim(89.64, 89.995)
    axes[1].set_title("(b) Accuracy vs. model size")
    axes[1].grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_ablation.png")
    plt.close(fig)


def fig_gradcam() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model("msa_lite")
    checkpoint = torch.load(CHECKPOINTS / "msa_lite_seed2026.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    normalized = datasets.CIFAR10(ROOT / "data", train=False, download=False, transform=eval_tf)
    raw = datasets.CIFAR10(ROOT / "data", train=False, download=False)
    loader = torch.utils.data.DataLoader(normalized, batch_size=128, shuffle=False, num_workers=0)
    all_probs = []
    with torch.no_grad():
        for images, _ in loader:
            all_probs.append(torch.softmax(model(images.to(device)), dim=1).cpu())
    probs = torch.cat(all_probs)
    labels = torch.tensor(normalized.targets)
    preds = probs.argmax(dim=1)
    chosen_classes = [0, 1, 2, 3, 8, 9]
    base_ds = result = RESULTS / "msa_lite_seed2026"
    metrics = load_json(base_ds / "metrics.json")
    indices = []
    for cls in chosen_classes:
        candidates = torch.where((labels == cls) & (preds == cls))[0]
        best = candidates[probs[candidates, cls].argmax()].item()
        indices.append(best)
    cam_engine = GradCAM(model, model.stage4)
    fig, axes = plt.subplots(2, len(indices), figsize=(8.2, 3.0))
    for col, idx in enumerate(indices):
        image_tensor = normalized[idx][0].unsqueeze(0).to(device)
        cam, pred, probability = cam_engine(image_tensor)
        original = raw.data[idx]
        heat = plt.get_cmap("jet")(cam)[..., :3]
        overlay = np.clip(0.58 * original.astype(float) / 255.0 + 0.42 * heat, 0, 1)
        axes[0, col].imshow(original)
        axes[1, col].imshow(overlay)
        axes[0, col].set_title(f"{CIFAR10_CLASSES[pred]}\n{probability[pred]:.2f}", fontsize=7.2)
        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
    axes[0, 0].set_ylabel("Input", fontsize=8)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=8)
    fig.text(0.5, 0.005, "Input images (top) and Grad-CAM overlays (bottom); titles show predicted class and confidence",
             ha="center", fontsize=7.3, color="#444444")
    fig.subplots_adjust(wspace=0.08, hspace=0.20, bottom=0.10)
    fig.savefig(FIGURES / "fig_gradcam.png")
    plt.close(fig)
    cam_engine.close()


def fig_tsne() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model("msa_lite")
    checkpoint = torch.load(CHECKPOINTS / "msa_lite_seed2026.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.CIFAR10(ROOT / "data", train=False, download=False, transform=eval_tf)
    per_class = 180
    selected = []
    for cls in range(10):
        selected.extend([i for i, y in enumerate(dataset.targets) if y == cls][:per_class])
    features = []
    labels = []
    with torch.no_grad():
        for start in range(0, len(selected), 128):
            batch_idx = selected[start:start + 128]
            images = torch.stack([dataset[i][0] for i in batch_idx]).to(device)
            features.append(extract_features(model, images).cpu())
            labels.extend(dataset.targets[i] for i in batch_idx)
    features_np = torch.cat(features).numpy()
    labels_np = np.asarray(labels)
    embedding = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                     max_iter=1000, random_state=42).fit_transform(features_np)
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    cmap = plt.get_cmap("tab10")
    for cls, name in enumerate(CIFAR10_CLASSES):
        mask = labels_np == cls
        ax.scatter(embedding[mask, 0], embedding[mask, 1], s=5.5, alpha=0.72,
                   color=cmap(cls), label=name, edgecolors="none")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.set_title("t-SNE projection of MSA-LiteNet penultimate features")
    ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_tsne.png")
    plt.close(fig)


def box(ax, x, y, w, h, text, face="#EAF1F8", edge="#4C78A8", fontsize=7.4, bold=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                           linewidth=1.0, facecolor=face, edgecolor=edge)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", color="#1F2937")


def arrow(ax, xy1, xy2, color="#4C78A8", style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=9,
                                 linewidth=1.05, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.01, 0.965, "MSA-LiteNet overview", fontsize=10.5, fontweight="bold", color="#1F2937")
    y, h = 0.79, 0.115
    boxes = [
        (0.008, 0.112, "Input\n3x32x32", "#F3F4F6", "#6B7280"),
        (0.136, 0.110, "Stem\n3x3 conv, 32", "#EAF1F8", "#4C78A8"),
        (0.262, 0.140, "Stage 1\n2xResBlock, 32", "#EAF1F8", "#4C78A8"),
        (0.418, 0.140, "Stage 2\n2xResBlock, 64/s2", "#EAF1F8", "#4C78A8"),
        (0.574, 0.140, "Stage 3\n2xResBlock, 128/s2", "#EAF1F8", "#4C78A8"),
        (0.730, 0.150, "Stage 4\nMultiScale + CBAM\n256/s2", "#FFF3DC", "#F58518"),
        (0.895, 0.098, "GAP + FC\n10 classes", "#E8F5E9", "#54A24B"),
    ]
    for x, w, text, face, edge in boxes:
        box(ax, x, y, w, h, text, face=face, edge=edge, fontsize=6.25)
    for left, right in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (left[0] + left[1], y + h / 2), (right[0], y + h / 2))

    ax.text(0.01, 0.685, "Final-stage multi-scale residual block (MS-ResBlock)",
            fontsize=8.7, fontweight="bold", color="#1F2937")
    box(ax, 0.03, 0.42, 0.125, 0.095, "Input\nfeature", face="#F3F4F6", edge="#6B7280", fontsize=6.8)
    box(ax, 0.225, 0.515, 0.225, 0.090, "3x3 Conv + BN + ReLU\nlocal detail (half channels)",
        face="#EAF1F8", edge="#4C78A8", fontsize=6.5)
    box(ax, 0.225, 0.325, 0.225, 0.100, "Dilated 3x3 Conv + BN + ReLU\ndilation=2, 5x5 context (half channels)",
        face="#FFF3DC", edge="#F58518", fontsize=6.25)
    box(ax, 0.515, 0.42, 0.145, 0.095, "Concatenate\n+ 1x1 Conv/BN", face="#EAF1F8", edge="#4C78A8", fontsize=6.6)
    box(ax, 0.705, 0.42, 0.185, 0.095, "CBAM\nchannel -> spatial", face="#E8F5E9", edge="#54A24B", fontsize=6.6)
    box(ax, 0.705, 0.330, 0.185, 0.050, "+ shortcut, ReLU", face="#F3F4F6", edge="#6B7280", fontsize=6.5)
    arrow(ax, (0.155, 0.468), (0.225, 0.555), rad=-0.14)
    arrow(ax, (0.155, 0.468), (0.225, 0.375), rad=0.14)
    arrow(ax, (0.450, 0.558), (0.515, 0.490), rad=0.12)
    arrow(ax, (0.450, 0.375), (0.515, 0.445), rad=-0.12)
    arrow(ax, (0.660, 0.468), (0.705, 0.468))
    arrow(ax, (0.798, 0.42), (0.798, 0.380), color="#54A24B")
    # Residual shortcut from input to addition.
    arrow(ax, (0.090, 0.42), (0.090, 0.245), color="#777777")
    arrow(ax, (0.090, 0.245), (0.905, 0.245), color="#777777")
    arrow(ax, (0.905, 0.245), (0.905, 0.355), rad=0.0, color="#777777")
    arrow(ax, (0.905, 0.355), (0.890, 0.355), color="#777777")
    ax.text(0.47, 0.265, "identity / 1x1 projection shortcut", fontsize=6.5, color="#555555", ha="center")
    ax.text(0.5, 0.075, "The two branches split the output channel budget and fuse complementary receptive fields before attention.",
            fontsize=6.9, color="#444444", ha="center")
    fig.savefig(FIGURES / "fig_architecture.png", bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    fig_samples()
    fig_architecture()
    fig_training_curves()
    fig_confusion_matrix()
    fig_ablation()
    fig_gradcam()
    fig_tsne()
    print(f"Figures saved to {FIGURES}")
    for path in sorted(FIGURES.glob("*.png")):
        print(f"  {path.name}: {path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()


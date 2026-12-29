"""Lightweight image classifiers implemented for the course project.

The implementations are intentionally self-contained and rely only on basic
PyTorch layers. No model source code is copied from third-party repositories.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    """Standard convolution followed by batch normalisation and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class PlainCNN(nn.Module):
    """A compact VGG-style baseline trained from scratch.

    Four stages contain two 3x3 convolutions each. Spatial downsampling is
    performed by max pooling, and global average pooling removes the large
    fully connected layers used by early CNN classifiers.
    """

    def __init__(self, num_classes: int = 10, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.stem = ConvBNAct(3, widths[0], 3, 1, 1)
        blocks: list[nn.Module] = []
        in_ch = widths[0]
        for out_ch in widths:
            blocks.extend([
                ConvBNAct(in_ch, out_ch, 3, 1, 1),
                ConvBNAct(out_ch, out_ch, 3, 1, 1),
                nn.MaxPool2d(2),
            ])
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(widths[-1], num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class ChannelAttention(nn.Module):
    """Channel attention with shared two-layer MLP (CBAM-style)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_desc = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_desc = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg_desc + max_desc)


class SpatialAttention(nn.Module):
    """Spatial attention that fuses channel-wise average and maximum maps."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        weight = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * weight


class CBAM(nn.Module):
    """Sequential channel attention and spatial attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel(x)
        return self.spatial(x)


class ResidualBasicBlock(nn.Module):
    """Standard two-layer residual block used in stages 1-3."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class MultiScaleResidualBlock(nn.Module):
    """Final-stage residual block with multi-scale fusion and optional CBAM.

    In multi-scale mode, a 3x3 convolution and a dilated 3x3 convolution
    (dilation=2, effective 5x5 receptive field) each produce half of the
    output channels. Their responses are concatenated and fused by a 1x1
    convolution. In single-scale mode, one 3x3 convolution produces all
    output channels; a 1x1 convolution is kept so that parameter count and
    depth remain comparable in the ablation study.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2,
                 use_multiscale: bool = True, use_attention: bool = True):
        super().__init__()
        self.use_multiscale = use_multiscale
        if use_multiscale:
            branch_ch = out_ch // 2
            self.local = nn.Sequential(
                nn.Conv2d(in_ch, branch_ch, 3, stride, 1, bias=False),
                nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True))
            self.context = nn.Sequential(
                nn.Conv2d(in_ch, branch_ch, 3, stride, 2, dilation=2, bias=False),
                nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True))
            fused_ch = branch_ch * 2
        else:
            self.local = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
                nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
            self.context = None
            fused_ch = out_ch
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.attention = CBAM(out_ch) if use_attention else nn.Identity()
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        if self.use_multiscale:
            fused = torch.cat([local, self.context(x)], dim=1)
        else:
            fused = local
        out = self.attention(self.fuse(fused))
        return self.act(out + self.shortcut(x))


class MSALiteNet(nn.Module):
    """Multi-scale attention lightweight residual network (MSA-LiteNet).

    The network uses a 3x3 stem, two residual basic blocks at each of the
    first two stages, two residual blocks at the third stage, and a
    multi-scale residual block with CBAM at the fourth stage. The classifier
    uses global average pooling and dropout (0.1).
    """

    def __init__(self, num_classes: int = 10,
                 widths: tuple[int, int, int, int] = (32, 64, 128, 256),
                 use_multiscale: bool = True, use_attention: bool = True):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = ConvBNAct(3, c1, 3, 1, 1)
        self.stage1 = nn.Sequential(
            ResidualBasicBlock(c1, c1, 1),
            ResidualBasicBlock(c1, c1, 1),
        )
        self.stage2 = nn.Sequential(
            ResidualBasicBlock(c1, c2, 2),
            ResidualBasicBlock(c2, c2, 1),
        )
        self.stage3 = nn.Sequential(
            ResidualBasicBlock(c2, c3, 2),
            ResidualBasicBlock(c3, c3, 1),
        )
        self.stage4 = MultiScaleResidualBlock(
            c3, c4, stride=2, use_multiscale=use_multiscale,
            use_attention=use_attention)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.1)
        self.classifier = nn.Linear(c4, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    architecture: str
    use_multiscale: bool
    use_attention: bool
    label_smoothing: float


MODEL_SPECS: dict[str, ModelSpec] = {
    "plain_ce": ModelSpec("plain_ce", "plain", False, False, 0.0),
    "plain_ls": ModelSpec("plain_ls", "plain", False, False, 0.1),
    "res_single": ModelSpec("res_single", "lite", False, False, 0.1),
    "ms_noattn": ModelSpec("ms_noattn", "lite", True, False, 0.1),
    "single_attn": ModelSpec("single_attn", "lite", False, True, 0.1),
    "msa_lite": ModelSpec("msa_lite", "lite", True, True, 0.1),
    "tune_msa05": ModelSpec("tune_msa05", "lite", True, True, 0.05),
}


def build_model(name: str, num_classes: int = 10) -> tuple[nn.Module, ModelSpec]:
    """Build a model by its experiment name."""
    if name not in MODEL_SPECS:
        raise ValueError(f"Unknown model name: {name}. Available: {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[name]
    if spec.architecture == "plain":
        model = PlainCNN(num_classes=num_classes)
    elif spec.architecture == "lite":
        model = MSALiteNet(num_classes=num_classes,
                           use_multiscale=spec.use_multiscale,
                           use_attention=spec.use_attention)
    else:  # pragma: no cover - defensive guard
        raise ValueError(spec.architecture)
    return model, spec


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



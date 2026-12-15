"""Single-channel ResNet18 encoder and UPerNet context and pyramid fusion."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _norm(channels: int) -> nn.Module:
    return nn.GroupNorm(1, channels)


def _conv(
    in_channels: int,
    out_channels: int,
    kernel: int = 3,
    stride: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    padding = dilation * (kernel // 2)
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        ),
        _norm(out_channels),
        nn.ReLU(inplace=True),
    )


class _DenseSegmenter(nn.Module):
    classification_prefixes = ("classifier.",)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(inputs)[0]


class _ResNet18Pyramid(nn.Module):
    channels = (64, 64, 128, 256, 512)

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import resnet18

        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu)
        self.pool = model.maxpool
        self.layers = nn.ModuleList([model.layer1, model.layer2, model.layer3, model.layer4])

    def forward(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        stem = self.stem(inputs)
        values = self.pool(stem)
        features = []
        for layer in self.layers:
            values = layer(values)
            features.append(values)
        return [stem, *features]


class _PyramidPooling(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        branch = max(8, out_channels // 4)
        self.pools = (1, 2, 3, 6)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(size),
                    nn.Conv2d(in_channels, branch, 1, bias=False),
                    _norm(branch),
                    nn.ReLU(inplace=True),
                )
                for size in self.pools
            ]
        )
        self.fuse = _conv(in_channels + branch * len(self.pools), out_channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        size = values.shape[-2:]
        pooled = [values]
        pooled.extend(
            F.interpolate(branch(values), size, mode="bilinear", align_corners=False)
            for branch in self.branches
        )
        return self.fuse(torch.cat(pooled, dim=1))


class _FPNFuse(nn.Module):
    def __init__(self, channels: Sequence[int], width: int = 96) -> None:
        super().__init__()
        self.laterals = nn.ModuleList(
            [nn.Conv2d(int(channel), width, 1) for channel in channels]
        )
        self.smooth = nn.ModuleList([_conv(width, width) for _ in channels])
        self.fuse = _conv(width * len(channels), width)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        pyramid = [layer(value) for layer, value in zip(self.laterals, features)]
        for index in range(len(pyramid) - 1, 0, -1):
            pyramid[index - 1] = pyramid[index - 1] + F.interpolate(
                pyramid[index],
                pyramid[index - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        pyramid = [layer(value) for layer, value in zip(self.smooth, pyramid)]
        size = pyramid[0].shape[-2:]
        return self.fuse(
            torch.cat(
                [
                    (
                        value
                        if value.shape[-2:] == size
                        else F.interpolate(value, size, mode="bilinear", align_corners=False)
                    )
                    for value in pyramid
                ],
                dim=1,
            )
        )


class SeismicUPerNet(_DenseSegmenter):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.encoder = _ResNet18Pyramid()
        self.ppm = _PyramidPooling(512, 128)
        self.fpn = _FPNFuse((64, 128, 256, 128), 96)
        self.classifier = nn.Conv2d(96, classes, 3, padding=1)

    def forward_with_features(self, inputs: torch.Tensor):
        size = inputs.shape[-2:]
        encoded = self.encoder(inputs)[1:]
        encoded[-1] = self.ppm(encoded[-1])
        values = self.fpn(encoded)
        features = F.interpolate(values, size, mode="bilinear", align_corners=False)
        return self.classifier(features), features

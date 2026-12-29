"""Lightweight 2D U-Net surrogate model for AeroGuard-Sim.

Designed for 128x128 spatial grids with fast training and low-latency
inference on consumer 8GB VRAM GPUs (e.g., NVIDIA RTX 4060).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BatchNorm2d -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Downsampling stage: MaxPool2d followed by a DoubleConv block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    """Upsampling stage with skip-connection concatenation."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if odd input dimensions ever cause a 1-pixel mismatch
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = nn.functional.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class AeroGuardUNet(nn.Module):
    """Compact 4-level 2D U-Net predicting pressure, thermal, and stress fields.

    Args:
        in_channels: Number of input channels (default: 5).
        out_channels: Number of target heatmap channels (default: 3).
        base_channels: Channel width at the first encoder stage (default: 32).
        use_sigmoid: Apply final Sigmoid activation (True for [0, 1] v1.0 maps,
            False for unbounded standardized v2.0 CFD regression).
    """

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 3,
        base_channels: int = 32,
        use_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        c1 = base_channels          # 32  (128x128)
        c2 = base_channels * 2      # 64  (64x64)
        c3 = base_channels * 4      # 128 (32x32)
        c4 = base_channels * 8      # 256 (16x16)
        c5 = base_channels * 16     # 512 (8x8 bottleneck)

        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DownBlock(c1, c2)
        self.enc3 = DownBlock(c2, c3)
        self.enc4 = DownBlock(c3, c4)
        self.bottleneck = DownBlock(c4, c5)

        self.dec4 = UpBlock(c5, c4)
        self.dec3 = UpBlock(c4, c3)
        self.dec2 = UpBlock(c3, c2)
        self.dec1 = UpBlock(c2, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)
        self.use_sigmoid = use_sigmoid
        self.activation: nn.Module = nn.Sigmoid() if use_sigmoid else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass producing predicted spatial field tensors."""
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b = self.bottleneck(s4)

        x = self.dec4(b, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        return self.activation(self.head(x))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

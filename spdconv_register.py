"""Shared SPD-Conv module and Ultralytics registration helper for BacilliNet12."""
from __future__ import annotations

import torch
import torch.nn as nn
import ultralytics.nn.modules.conv as conv_mod
import ultralytics.nn.tasks as tasks
from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """Space-to-Depth Convolution (scale=2) followed by non-strided 3x3 Conv."""

    def __init__(self, c1: int, c2: int, dimension: int = 1):
        super().__init__()
        self.d = dimension
        self.conv = Conv(c1 * 4, c2, k=3, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [
                x[..., ::2, ::2],
                x[..., 1::2, ::2],
                x[..., ::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=self.d,
        )
        return self.conv(x)


def register_spdconv() -> None:
    """Register SPDConv in Ultralytics so YAML models and .pt weights load cleanly."""
    conv_mod.SPDConv = SPDConv
    tasks.SPDConv = SPDConv

"""SPD-Conv module and its registration in Ultralytics (tested with Ultralytics 8.4.157).

register_spdconv() does two things:
  1. exposes SPDConv as ultralytics.nn.modules.conv.SPDConv, the import path
     stored in the released checkpoints, so the .pt files load;
  2. adds SPDConv to the channel-aware modules of Ultralytics' parse_model, so
     the YAML entry [-1, 1, SPDConv, [64]] gets c1 from the previous layer and
     c2 scaled by the model width (64 x 0.25 = 16 for the Nano scale).
"""
from __future__ import annotations

import inspect

import torch
import torch.nn as nn
import ultralytics.nn.modules.conv as conv_mod
import ultralytics.nn.tasks as tasks
from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """Space-to-depth (scale 2) followed by a non-strided 3x3 Conv with BN and SiLU.

    Every 2 x 2 pixel block is moved into the channel dimension (C -> 4C,
    H x W -> H/2 x W/2), so no pixel is discarded when the resolution is halved.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k=3, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        return self.conv(x)


# Same import path as in the released checkpoints, so newly saved models match them.
SPDConv.__module__ = conv_mod.__name__


def _add_to_parse_model() -> None:
    if getattr(tasks.parse_model, "spdconv_registered", False):
        return
    src = inspect.getsource(tasks.parse_model)
    marker = "base_modules = frozenset(\n        {\n"
    if marker not in src:
        raise RuntimeError("Unsupported Ultralytics version: parse_model has no base_modules set; "
                           "use Ultralytics 8.4.157 (see requirements.txt).")
    src = src.replace(marker, marker + "            SPDConv,\n", 1)
    exec(compile(src, inspect.getsourcefile(tasks), "exec"), tasks.__dict__)
    tasks.parse_model.spdconv_registered = True


def register_spdconv() -> None:
    """Make SPDConv loadable from checkpoints and buildable from YAML files."""
    conv_mod.SPDConv = SPDConv
    tasks.SPDConv = SPDConv
    _add_to_parse_model()

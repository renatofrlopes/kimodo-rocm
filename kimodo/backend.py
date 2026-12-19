# SPDX-License-Identifier: Apache-2.0
# Part of the kimodo-rocm project (unofficial ROCm port; not affiliated with NVIDIA).
"""GPU backend introspection: tells ROCm (HIP) and CUDA builds of PyTorch apart.

PyTorch's ROCm build answers to the ``torch.cuda`` API, so the rest of Kimodo keeps using
``"cuda"`` device strings; this module only reports what is actually underneath.
"""

import re
from typing import List, Optional

import torch

_IGPU_NAME = re.compile(r"Radeon\(TM\) Graphics|Radeon Graphics$")


def is_rocm() -> bool:
    """True when this PyTorch is a ROCm/HIP build."""
    return torch.version.hip is not None


def gpu_arch(index: int = 0) -> Optional[str]:
    """GPU architecture name such as ``"gfx1201"`` (ROCm) or ``"sm_89"`` (CUDA); None without a GPU."""
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        return None
    props = torch.cuda.get_device_properties(index)
    arch = getattr(props, "gcnArchName", None)
    if arch:
        return arch.split(":")[0]
    return f"sm_{props.major}{props.minor}"


def pick_discrete_device_index(names: List[str]) -> int:
    """Index of the first device that is not an integrated Radeon GPU, else 0."""
    for index, name in enumerate(names):
        if not _IGPU_NAME.search(name):
            return index
    return 0


def describe() -> str:
    """One line describing torch, its GPU runtime and device 0."""
    runtime = f"HIP {torch.version.hip}" if is_rocm() else f"CUDA {torch.version.cuda}"
    if torch.cuda.is_available():
        device = f"{torch.cuda.get_device_name(0)} ({gpu_arch(0)})"
    else:
        device = "no GPU visible (check HIP_VISIBLE_DEVICES and the AMD driver)"
    return f"torch {torch.__version__} | {runtime} | {device}"

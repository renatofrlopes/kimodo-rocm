# SPDX-License-Identifier: Apache-2.0
# Part of the kimodo-rocm project (unofficial ROCm port; not affiliated with NVIDIA).
"""Linear blend skinning shared by the SOMA and SMPL-X skinning classes.

Upstream computed the per-vertex transform with a broadcasted batched matmul
(``affine[..., V, W, 3, 4] @ vertex[..., V, 1, 4, 1]``). On ROCm 7.2 / PyTorch 2.9 / gfx1201
(Radeon RX 9000 series) that call returns wrong values, which shows up as a distorted body mesh.
The multiply-and-sum below is mathematically identical and correct on CPU, CUDA and HIP.
Workaround first published by JadenChun in the ``rocm-wsl-port`` branch of a kimodo fork.
"""

import torch


def linear_blend_skin(
    affine_mat: torch.Tensor,
    bind_vertices: torch.Tensor,
    lbs_indices: torch.Tensor,
    lbs_weights: torch.Tensor,
) -> torch.Tensor:
    """Skin bind-pose vertices.

    Args:
        affine_mat: Per-joint ``posed @ bind_inverse`` transforms, top 3 rows: ``[..., J, 3, 4]``.
        bind_vertices: Bind-pose vertices, batch dims broadcastable to ``...``: ``[..., V, 3]``.
        lbs_indices: Joint index of each vertex influence: ``[V, W]``.
        lbs_weights: Weight of each influence, batch dims broadcastable to ``...``: ``[..., V, W]``.

    Returns:
        Skinned vertices ``[..., V, 3]``.
    """
    homogeneous = torch.cat([bind_vertices, torch.ones_like(bind_vertices[..., 0:1])], dim=-1)  # [..., V, 4]
    joint_affines = affine_mat[..., lbs_indices, :, :]  # [..., V, W, 3, 4]
    per_influence = (joint_affines * homogeneous[..., None, None, :]).sum(dim=-1)  # [..., V, W, 3]
    return (per_influence * lbs_weights[..., None]).sum(dim=-2)  # [..., V, 3]

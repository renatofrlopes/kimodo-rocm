"""Forward kinematics must give the same answer on the GPU (ROCm/CUDA) as on the CPU."""

from types import SimpleNamespace

import pytest
import torch

from kimodo.skeleton.kinematics import batch_rigid_transform, joints_from_global_rots

NUM_JOINTS = 24
# A small tree: a spine 0-1-2-3 with branches, so FK has several levels and siblings per level.
PARENTS = torch.tensor([-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 3, 13, 14, 15, 3, 17, 18, 19, 4, 21, 22])


def random_rotations(*shape: int) -> torch.Tensor:
    """Uniform-ish random rotation matrices with shape ``(*shape, 3, 3)`` and det = +1."""
    q, r = torch.linalg.qr(torch.randn(*shape, 3, 3))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    det = torch.det(q)
    q[..., :, 0] = q[..., :, 0] * det.unsqueeze(-1)
    return q


@pytest.mark.gpu
def test_batch_rigid_transform_parity(gpu_device):
    torch.manual_seed(0)
    rot_mats = random_rotations(4, NUM_JOINTS)
    joints = torch.randn(4, NUM_JOINTS, 3)

    cpu_out = batch_rigid_transform(rot_mats, joints, PARENTS, 0)
    gpu_out = batch_rigid_transform(rot_mats.to(gpu_device), joints.to(gpu_device), PARENTS.to(gpu_device), 0)

    assert len(cpu_out) == len(gpu_out) == 2
    for cpu_t, gpu_t in zip(cpu_out, gpu_out):
        torch.testing.assert_close(gpu_t.cpu(), cpu_t, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_joints_from_global_rots_parity(gpu_device):
    torch.manual_seed(1)
    global_rots = random_rotations(2, 60, NUM_JOINTS)
    root_positions = torch.randn(2, 60, 3)
    neutral_joints = torch.randn(NUM_JOINTS, 3)

    def skeleton_on(device):
        return SimpleNamespace(neutral_joints=neutral_joints.to(device), joint_parents=PARENTS.to(device), root_idx=0)

    cpu_out = joints_from_global_rots(global_rots, root_positions, skeleton_on("cpu"))
    gpu_out = joints_from_global_rots(
        global_rots.to(gpu_device), root_positions.to(gpu_device), skeleton_on(gpu_device)
    )

    torch.testing.assert_close(gpu_out.cpu(), cpu_out, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_soma77_long_clip_parity(gpu_device):
    """Real 77-joint SOMA skeleton over a 300-frame clip (the ROCm LBS bug was size-dependent)."""
    from kimodo.skeleton import SOMASkeleton77

    skeleton = SOMASkeleton77()
    parents = skeleton.joint_parents
    torch.manual_seed(2)
    rot_mats = random_rotations(300, len(parents))
    joints = skeleton.neutral_joints.expand(300, -1, -1).contiguous()

    cpu_out = batch_rigid_transform(rot_mats, joints, parents, 0)
    gpu_out = batch_rigid_transform(rot_mats.to(gpu_device), joints.to(gpu_device), parents.to(gpu_device), 0)

    for cpu_t, gpu_t in zip(cpu_out, gpu_out):
        torch.testing.assert_close(gpu_t.cpu(), cpu_t, atol=1e-4, rtol=1e-4)

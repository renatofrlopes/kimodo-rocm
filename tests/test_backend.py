import pytest
import torch

from kimodo import backend


def test_pick_discrete_skips_igpu():
    assert backend.pick_discrete_device_index(["AMD Radeon(TM) Graphics", "AMD Radeon RX 9070"]) == 1


def test_pick_discrete_defaults_to_zero():
    assert backend.pick_discrete_device_index(["AMD Radeon RX 9070"]) == 0


@pytest.mark.gpu
def test_backend_selects_discrete_gpu(gpu_device):
    assert backend.is_rocm()
    assert "RX 9070" in torch.cuda.get_device_name(0)
    assert backend.gpu_arch(0) == "gfx1201"

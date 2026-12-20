"""The demo must treat ROCm/HIP runtime errors as fatal, like CUDA ones, so it restarts itself."""

import pytest

from kimodo.demo.app import is_fatal_gpu_error


@pytest.mark.parametrize(
    "message",
    [
        "HIP error: an illegal memory access was encountered",
        "hipErrorLaunchFailure",
        "CUDA error: device-side assert triggered",
    ],
)
def test_health_check_detects_hip_error(message):
    assert is_fatal_gpu_error(message)


def test_ordinary_error_is_not_fatal():
    assert not is_fatal_gpu_error("shape mismatch: [2, 3] vs [3, 2]")

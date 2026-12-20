"""HIP (ROCm) errors while setting up a client must be logged and skipped, like CUDA errors."""

from types import SimpleNamespace

import pytest

from kimodo.demo.queue_manager import QueueManager


@pytest.mark.parametrize("message", ["HIP error: invalid device ordinal", "CUDA error: out of memory"])
def test_client_setup_gpu_error_is_not_reraised(message):
    manager = object.__new__(QueueManager)
    manager._queue = SimpleNamespace(try_activate=lambda client_id: True)

    def failing_setup(client):
        raise RuntimeError(message)

    manager._setup_demo_for_client = failing_setup
    manager.on_client_connect(SimpleNamespace(client_id=7))  # must not raise

"""rocm/kimodo_env.ps1 must pick the discrete GPU and keep the text encoder off a 16 GB card."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV_SCRIPT = ROOT / "rocm" / "kimodo_env.ps1"
VENV_PY = ROOT / ".venv-rocm" / "Scripts" / "python.exe"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="PowerShell launchers are Windows-only")


def run_with_env(command: str, **preset: str) -> list[str]:
    """Dot-source kimodo_env.ps1 in a fresh PowerShell, run `command`, return its output lines."""
    env = {k: v for k, v in os.environ.items() if k not in ("TEXT_ENCODER_DEVICE", "HIP_VISIBLE_DEVICES")}
    env.update(preset)
    script = f". '{ENV_SCRIPT}'; {command}"
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def test_launch_env_defaults():
    lines = run_with_env("$env:TEXT_ENCODER_DEVICE; $env:HIP_VISIBLE_DEVICES")
    assert lines[-2] == "cpu"
    assert lines[-1].isdigit()


def test_launch_env_keeps_explicit_text_encoder_device():
    lines = run_with_env("$env:TEXT_ENCODER_DEVICE", TEXT_ENCODER_DEVICE="cuda")
    assert lines[-1] == "cuda"


@pytest.mark.gpu
def test_stale_hip_visible_devices_does_not_hide_gpu(gpu_device):
    """This machine shipped with a user-level HIP_VISIBLE_DEVICES=1 that hid the only ROCm GPU."""
    lines = run_with_env(
        f"& '{VENV_PY}' -c \"import torch; print(torch.cuda.is_available())\"",
        HIP_VISIBLE_DEVICES="1",
    )
    assert lines[-1] == "True"

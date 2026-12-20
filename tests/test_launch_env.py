"""rocm/kimodo_env.ps1 must pick the discrete GPU and keep the text encoder off a 16 GB card."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV_SCRIPT = ROOT / "rocm" / "kimodo_env.ps1"
VENV_PY = ROOT / ".venv-rocm" / "Scripts" / "python.exe"
PROBE = ROOT / "tests" / "launch_probe.py"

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


def labelled(lines: list[str]) -> dict[str, str]:
    """Parse "KEY=value" lines printed by the PowerShell command; other lines (warnings) are ignored."""
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("WARNING"))


def test_launch_env_defaults():
    out = labelled(run_with_env('"TED=$env:TEXT_ENCODER_DEVICE"; "ALLOC=$env:PYTORCH_ALLOC_CONF"'))
    assert out["TED"] == "cpu"
    assert out["ALLOC"] == "expandable_segments:True"


def test_launch_env_keeps_explicit_text_encoder_device():
    out = labelled(run_with_env('"TED=$env:TEXT_ENCODER_DEVICE"', TEXT_ENCODER_DEVICE="cuda"))
    assert out["TED"] == "cuda"


def run_probe(**preset: str) -> dict[str, str]:
    return labelled(run_with_env(f"& '{VENV_PY}' -W ignore '{PROBE}'", **preset))


@pytest.mark.gpu
def test_launcher_selects_a_discrete_gpu(gpu_device):
    """The device the launcher exposes must be a real GPU that is not an integrated one."""
    out = run_probe()
    assert out["HIP"].isdigit()
    assert out["AVAILABLE"] == "True"
    assert out["INTEGRATED"] == "False"


@pytest.mark.gpu
def test_stale_hip_visible_devices_does_not_hide_gpu(gpu_device):
    """This machine shipped with a user-level HIP_VISIBLE_DEVICES=1 that hid the only ROCm GPU."""
    assert run_probe(HIP_VISIBLE_DEVICES="1")["AVAILABLE"] == "True"


@pytest.mark.gpu
def test_stale_cuda_visible_devices_does_not_hide_gpu(gpu_device):
    """HIP on Windows also honours CUDA_VISIBLE_DEVICES; a stale value must not hide the card."""
    assert run_probe(CUDA_VISIBLE_DEVICES="5")["AVAILABLE"] == "True"


@pytest.mark.gpu
def test_launch_env_describes_backend_once(gpu_device):
    """kimodo_env.ps1 records the backend line so launchers don't import torch a second time."""
    out = labelled(run_with_env('"DESC=$env:KIMODO_BACKEND_DESCRIPTION"'))
    assert out["DESC"].startswith("torch ")


def test_launcher_fails_when_executable_missing(tmp_path):
    """A half-finished setup (no kimodo_gen.exe) must make the launcher exit non-zero."""
    env = dict(os.environ, KIMODO_VENV=str(tmp_path))
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "rocm" / "generate.ps1"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert result.returncode != 0
    assert "kimodo_gen.exe" in result.stdout + result.stderr

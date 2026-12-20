"""rocm/kimodo_env.ps1 must pick the discrete GPU and choose a text encoder that fits it."""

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
    env = {k: v for k, v in os.environ.items() if k not in ("TEXT_ENCODER_DEVICE", "TEXT_ENCODER_QUANT", "HIP_VISIBLE_DEVICES", "KIMODO_HIP_DEVICE")}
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


ENCODER = '"TED=$env:TEXT_ENCODER_DEVICE"; "TEQ=$env:TEXT_ENCODER_QUANT"'


def test_launch_env_defaults():
    out = labelled(run_with_env('"ALLOC=$env:PYTORCH_ALLOC_CONF"'))
    assert out["ALLOC"] == "expandable_segments:True"


@pytest.mark.gpu
def test_default_text_encoder_is_8bit_on_the_gpu(gpu_device):
    """With 12 GiB or more of VRAM and bitsandbytes installed, the default is the 8-bit GPU encoder."""
    out = labelled(run_with_env(ENCODER))
    assert (out["TED"], out["TEQ"]) == ("cuda", "8bit")


def test_default_text_encoder_falls_back_to_cpu_without_a_usable_gpu():
    out = labelled(run_with_env(ENCODER, KIMODO_HIP_DEVICE="7"))  # no such device
    assert (out["TED"], out["TEQ"]) == ("cpu", "")


def test_explicit_cpu_text_encoder_is_kept():
    out = labelled(run_with_env(ENCODER, TEXT_ENCODER_DEVICE="cpu"))
    assert (out["TED"], out["TEQ"]) == ("cpu", "")


def test_explicit_cuda_text_encoder_is_kept():
    out = labelled(run_with_env(ENCODER, TEXT_ENCODER_DEVICE="cuda"))
    assert (out["TED"], out["TEQ"]) == ("cuda", "")


def test_quant_none_means_full_precision_on_the_cpu():
    out = labelled(run_with_env(ENCODER, TEXT_ENCODER_QUANT="none"))
    assert (out["TED"], out["TEQ"]) == ("cpu", "none")


def test_explicit_quant_puts_the_encoder_on_the_gpu():
    out = labelled(run_with_env(ENCODER, TEXT_ENCODER_QUANT="4bit"))
    assert (out["TED"], out["TEQ"]) == ("cuda", "4bit")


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
    """A stale HIP_VISIBLE_DEVICES (e.g. "1" when ROCm lists one GPU) must not hide the card."""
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

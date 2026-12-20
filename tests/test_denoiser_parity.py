"""One full denoising step of the real Kimodo model must agree between CPU and GPU.

Loads Kimodo-SOMA-RP-v1.2 from Hugging Face (downloads on first run). The text encoder is
replaced by synthetic features, so the 8B Llama encoder is not needed here.
"""

import pytest
import torch

MODEL_NAME = "Kimodo-SOMA-RP-v1.2"
TEXT_DIM = 4096  # LLM2Vec-Llama-3-8B hidden size
NUM_FRAMES, NUM_TOKENS, NUM_STEPS = 120, 16, 50


class StubTextEncoder(torch.nn.Module):
    """Stands in for LLM2Vec; never called because the test passes text features directly."""

    def forward(self, texts):  # pragma: no cover - must not be reached
        raise AssertionError("text encoder should not be called")


def load(device: str):
    from kimodo.model import load_model

    if device == "cpu":
        # The CPU load runs first and downloads the checkpoint: skip only when that fails
        # (no network / no Hugging Face access). GPU-side errors must fail the test.
        try:
            model = load_model(MODEL_NAME, device=device, text_encoder=StubTextEncoder())
        except (OSError, ValueError) as exc:
            pytest.skip(f"cannot load {MODEL_NAME}: {exc}")
    else:
        model = load_model(MODEL_NAME, device=device, text_encoder=StubTextEncoder())
    return model.to(device) if hasattr(model, "to") else model


def step_inputs(model, device: str):
    from kimodo.motion_rep.feature_utils import length_to_mask

    gen = torch.Generator().manual_seed(0)
    motion = torch.randn(1, NUM_FRAMES, model.motion_rep.motion_rep_dim, generator=gen)
    text_feat = torch.randn(1, NUM_TOKENS, TEXT_DIM, generator=gen)
    return dict(
        motion=motion.to(device),
        pad_mask=length_to_mask(torch.tensor([NUM_FRAMES], device=device)),
        text_feat=text_feat.to(device),
        text_pad_mask=torch.ones(1, NUM_TOKENS, dtype=torch.bool, device=device),
        t=torch.tensor([NUM_STEPS - 1], device=device),
        first_heading_angle=torch.zeros(1, device=device),
        motion_mask=None,
        observed_motion=None,
        num_denoising_steps=torch.tensor([NUM_STEPS], device=device),
        cfg_weight=[2.0, 2.0],
    )


@pytest.mark.gpu
@pytest.mark.slow
def test_denoiser_single_step_parity(gpu_device):
    cpu_model = load("cpu")
    cpu_out = cpu_model.denoising_step(**step_inputs(cpu_model, "cpu"))
    del cpu_model

    gpu_model = load(gpu_device)
    assert next(gpu_model.parameters()).device.type == "cuda"
    gpu_out = gpu_model.denoising_step(**step_inputs(gpu_model, gpu_device))

    assert torch.isfinite(gpu_out).all()
    torch.testing.assert_close(gpu_out.cpu(), cpu_out, atol=2e-3, rtol=2e-3)


def test_gpu_load_errors_are_not_skipped(monkeypatch):
    """Only a failed download may skip; a HIP/CUDA error while loading onto the GPU must fail the test."""
    import kimodo.model

    def fake_load_model(*args, device=None, **kwargs):
        raise RuntimeError("HIP error: out of memory")

    monkeypatch.setattr(kimodo.model, "load_model", fake_load_model)
    with pytest.raises(RuntimeError, match="HIP error"):
        load("cuda:0")

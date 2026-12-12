"""Prepared signals and frozen-encoder tokens, both saved on disk."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

CACHE = Path(__file__).resolve().parents[1] / "cache"


def prepare(path, onsets, device, size="tiny", duration=1.0, tag="sample"):
    """Meta's preprocessing: x (trials, channels, samples), channel_positions."""
    file = CACHE / f"{tag}_{device}_{size}_{duration}s_inputs.npz"
    if not file.exists():
        from universal_brain import load_processor

        inputs = load_processor(size, device=device)(path, starts=onsets, duration=duration)
        CACHE.mkdir(exist_ok=True)
        np.savez(file, **{k: v.numpy() for k, v in inputs.items()})
    with np.load(file) as saved:
        return {k: saved[k] for k in saved.files}


@lru_cache(maxsize=1)
def _encoder(size, device):
    from universal_brain import load_encoder

    encoder = load_encoder(size, device=device, progress=False).eval()
    # PyTorch for Windows is built without Flash Attention, which the encoder picks on
    # recent GPUs. This selects its own standard-attention path instead (same maths).
    for module in encoder.modules():
        if hasattr(module, "varlen"):
            module.varlen = False
    return encoder.to("cuda" if torch.cuda.is_available() else "cpu")


def encode(inputs, device, size="tiny", channels=None, tag="sample"):
    """Frozen tokens (trials, channels x patches, width).

    ``channels`` are selected BEFORE the encoder: it mixes information across channels,
    so selecting its tokens afterwards would leak the removed sensors.
    """
    n = inputs["x"].shape[1]
    channels = np.arange(n) if channels is None else np.sort(np.asarray(channels))
    key = hashlib.sha1(channels.astype("<i8").tobytes()).hexdigest()[:10]
    file = CACHE / f"{tag}_{device}_{size}_{inputs['x'].shape[2]}t_{len(channels)}ch_{key}.npy"
    if not file.exists():
        subset = {k: torch.from_numpy(v[:, channels]) for k, v in inputs.items()}
        with torch.no_grad():
            tokens = _encoder(size, device)(**subset)
        CACHE.mkdir(exist_ok=True)
        np.save(file, tokens.float().cpu().numpy())
    return np.load(file)


def spread_sensors(positions, k, rng):
    """k sensors spread over the head (farthest-point sampling from a random start).

    Uses positions only, never labels, so the choice cannot overfit the task.
    """
    n = len(positions)
    chosen = [int(rng.integers(n))]
    distance = np.full(n, np.inf)
    while len(chosen) < k:
        distance = np.minimum(
            distance, np.linalg.norm(positions - positions[chosen[-1]], axis=1)
        )
        left = np.setdiff1d(np.arange(n), chosen)
        best = left[np.isclose(distance[left], distance[left].max())]
        chosen.append(int(rng.choice(best)))
    return np.sort(chosen)

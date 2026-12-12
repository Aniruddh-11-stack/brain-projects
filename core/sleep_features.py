"""One vector per channel and 30-s epoch: frozen-model tokens, or band powers."""
import numpy as np
import torch

from core.features import CACHE, _encoder, prepare
from core.sleep_data import CHANNELS, EPOCH, load_night

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def band_powers(x, rate=200):
    """Log power in five bands: (epochs, channels, 5)."""
    from scipy.signal import welch

    freqs, power = welch(x, rate, nperseg=4 * rate, axis=-1)
    return np.stack([np.log(power[..., (freqs >= lo) & (freqs < hi)].mean(-1) + 1e-12)
                     for lo, hi in BANDS.values()], -1)


def night_features(night, size="tiny", channels=tuple(CHANNELS)):
    """``labels``, and ``model`` and ``bands`` (epochs, channels, features).

    Channels are dropped before the encoder, as it mixes information across them.
    Tokens are averaged over the 30 s, which keeps the whole dataset small on disk.
    """
    file = CACHE / f"hmc_{night}_{size}_{'-'.join(channels)}.npz"
    if not file.exists():
        raw, starts, labels = load_night(night)
        signals = CACHE / f"hmc_{night}_eeg_{size}_{EPOCH}s_inputs.npz"
        inputs = prepare(raw, starts, "eeg", size, EPOCH, tag=f"hmc_{night}")
        signals.unlink(missing_ok=True)  # ~90 MB a night, and quick to rebuild
        picked = [raw.ch_names.index(c) for c in channels]
        x = inputs["x"][:, picked]
        positions = inputs["channel_positions"][:, picked]
        with torch.no_grad():
            tokens = _encoder(size, "eeg")(x=torch.from_numpy(x), channel_positions=torch.from_numpy(positions))
        tokens = tokens.reshape(len(x), len(channels), -1, tokens.shape[-1]).mean(2)
        np.savez(file, model=tokens.float().numpy(), bands=band_powers(x), labels=labels)
    with np.load(file) as saved:
        return {k: saved[k] for k in saved.files}

"""One vector per channel and 30-s epoch: frozen-model tokens, or band powers."""
import numpy as np
import torch

from core.features import CACHE, _encoder, prepare
from core.sleep_data import CHANNELS, EPOCH, load_night

# Channel sets: all four, one front-and-back pair, and each channel alone.
SETS = [tuple(CHANNELS), ("F4", "O2"), *((c,) for c in CHANNELS)]

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def band_powers(x, rate=200):
    """Log power in five bands: (epochs, channels, 5)."""
    from scipy.signal import welch

    freqs, power = welch(x, rate, nperseg=4 * rate, axis=-1)
    return np.stack([np.log(power[..., (freqs >= lo) & (freqs < hi)].mean(-1) + 1e-12)
                     for lo, hi in BANDS.values()], -1)


def night_features(night, size="tiny", channels=tuple(CHANNELS)):
    """``labels``, and (epochs, channels, features) arrays for one channel set.

    ``model`` and ``spread`` are the mean and standard deviation of the frozen tokens
    over the 30 s; ``bands`` are band powers. Channels are dropped before the encoder, as
    it mixes information across them; the preprocessing before it treats each one alone.
    All of ``SETS`` are computed in one pass, as the preprocessing is the slow part.
    """
    name = lambda chosen: CACHE / f"hmc_{night}_{size}_{'-'.join(chosen)}_v2.npz"
    if not all(name(chosen).exists() for chosen in SETS):
        raw, starts, labels = load_night(night)
        signals = CACHE / f"hmc_{night}_eeg_{size}_{EPOCH}s_inputs.npz"
        inputs = prepare(raw, starts, "eeg", size, EPOCH, tag=f"hmc_{night}")
        signals.unlink(missing_ok=True)  # ~90 MB a night, and quick to rebuild
        for chosen in SETS:
            picked = [raw.ch_names.index(c) for c in chosen]
            x, positions = inputs["x"][:, picked], inputs["channel_positions"][:, picked]
            means, spreads = [], []
            for part in np.array_split(np.arange(len(x)), max(1, len(x) // 128)):
                with torch.no_grad():
                    tokens = _encoder(size, "eeg")(x=torch.from_numpy(x[part]),
                                                   channel_positions=torch.from_numpy(positions[part]))
                tokens = tokens.float().reshape(len(part), len(chosen), -1, tokens.shape[-1])
                means.append(tokens.mean(2).cpu().numpy())
                spreads.append(tokens.std(2).cpu().numpy())
            np.savez(name(chosen), model=np.concatenate(means), spread=np.concatenate(spreads),
                     bands=band_powers(x), labels=labels)
    with np.load(name(channels)) as saved:
        return {k: saved[k] for k in saved.files}

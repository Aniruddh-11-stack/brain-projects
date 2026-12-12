"""Photos and brain responses as numbers, saved in the cache."""
import numpy as np
import torch

from core.features import CACHE, _encoder
from core.things_data import FOLDER, events, image_list, open_recording

GROUP = 8  # channels prepared at a time: the preprocessing treats each one alone


def photo_features(split, batch=64):
    """NeuralBench's image target: DINOv2-large, layer 16 of 24, averaged over tokens."""
    file = CACHE / f"things_{split}_dinov2.npy"
    if not file.exists():
        from PIL import Image
        from transformers import AutoImageProcessor, Dinov2Model

        name = "facebook/dinov2-large"
        processor = AutoImageProcessor.from_pretrained(name)
        model = Dinov2Model.from_pretrained(name, dtype=torch.float16).to("cuda").eval()
        folder = FOLDER / {"train": "training_images", "test": "test_images"}[split]
        paths, out = [folder / a / b for a, b in image_list()[split]], []
        for i in range(0, len(paths), batch):
            images = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
            x = processor(images=images, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            with torch.no_grad():
                states = model(x, output_hidden_states=True).hidden_states
            assert len(states) == 25
            out.append(states[16].float().mean(1).cpu().numpy())
        np.save(file, np.concatenate(out))
    return np.load(file)


def _prepared(subject, session, run):
    """Meta's preprocessing of 1 s after each photo: (x on disk, positions, photo index)."""
    import mne
    from universal_brain import load_processor

    data, fields = open_recording(FOLDER / f"sub-{subject:02}" / f"ses-{session:02}" / f"raw_eeg_{run}.npy")
    at, codes = events(data, fields)
    rate = fields["sfreq"]
    keep = (codes < 99999) & (at + rate <= data.shape[1])  # 99999 marks the attention task
    at, codes = at[keep], codes[keep]
    names = fields["ch_names"][:-1]
    x = np.lib.format.open_memmap(CACHE / "things_x.npy", "w+", "float32", (len(at), len(names), 200))
    positions = []
    for i in range(0, len(names), GROUP):
        info = mne.create_info(names[i:i + GROUP], rate, "eeg")
        raw = mne.io.RawArray(np.array(data[i:min(i + GROUP, len(names))]), info, verbose="ERROR")
        raw.set_montage("standard_1020")
        # A new processor each time, as it keeps every recording it has read in memory.
        part = load_processor("tiny", device="eeg")(raw, starts=at / rate, duration=1.0)
        x[:, i:i + GROUP] = part["x"].numpy()
        positions.append(part["channel_positions"][0])
    return x, torch.cat(positions), codes - 1


def brain_features(subject, session, run):
    """Features of one run: averaged per photo for training runs, every showing for test runs.

    ``signal`` (n, 63, 200) is the prepared signal and ``model`` (n, 63 x 2, 192) the frozen
    tokens, both standardised with the mean and spread of the session's TRAINING run.
    """
    file = CACHE / f"things_s{subject}_{session}_{run}.npz"
    if not file.exists():
        scale_file = CACHE / f"things_s{subject}_{session}_scale.npz"
        if run == "test" and not scale_file.exists():
            brain_features(subject, session, "training")
        x, positions, photo = _prepared(subject, session, run)
        encoder, saved = _encoder("tiny", "eeg"), {"photo": photo}
        unique, index = np.unique(photo, return_inverse=True)
        index = torch.from_numpy(index).cuda()
        if run == "training":
            saved = {"photo": unique, "shows": np.bincount(index.cpu().numpy())}
        sums, rows = {}, {"signal": [], "model": []}
        moments = {}
        scale = None if run == "training" else {k: torch.from_numpy(v).cuda() for k, v in np.load(scale_file).items()}
        for i in range(0, len(x), 256):
            part = torch.from_numpy(np.array(x[i:i + 256])).cuda()
            with torch.no_grad():
                tokens = encoder(x=part, channel_positions=positions.cuda().expand(len(part), -1, -1)).float()
            for key, value in (("signal", part), ("model", tokens)):
                assert torch.isfinite(value).all()
                if run == "training":
                    if key not in sums:
                        sums[key] = torch.zeros(len(unique), *value.shape[1:], device="cuda")
                        moments[key] = [torch.zeros(value.shape[1:], device="cuda", dtype=torch.float64) for _ in range(2)]
                    sums[key].index_add_(0, index[i:i + 256], value)
                    moments[key][0] += value.double().sum(0)
                    moments[key][1] += value.double().square().sum(0)
                else:
                    value = (value - scale[f"{key}_mean"]) / scale[f"{key}_std"]
                    rows[key].append(value.half().cpu().numpy())
        if run == "training":
            scale = {}
            for key, (first, second) in moments.items():
                mean = first / len(x)
                scale[f"{key}_mean"] = mean.float()
                scale[f"{key}_std"] = ((second / len(x) - mean**2).clamp(min=0).sqrt() + 1e-6).float()
                shows = torch.from_numpy(saved["shows"]).cuda().view(-1, *[1] * mean.ndim)
                sums[key] = (sums[key] / shows - scale[f"{key}_mean"]) / scale[f"{key}_std"]
                saved[key] = sums[key].half().cpu().numpy()
            np.savez(scale_file, **{k: v.cpu().numpy() for k, v in scale.items()})
        else:
            saved.update({k: np.concatenate(v) for k, v in rows.items()})
        np.savez(file, **saved)
        del x
        (CACHE / "things_x.npy").unlink()
    return np.load(file)

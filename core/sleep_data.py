"""HMC sleep staging (PhysioNet, CC BY 4.0): 151 nights, 4 EEG channels, 5 stages."""
import hashlib
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STAGES = ["W", "N1", "N2", "N3", "R"]
CHANNELS = ["F4", "C4", "O2", "C3"]  # referenced to the opposite mastoid (M1 or M2)
EPOCH = 30.0  # s, one scored stage
FOLDER = Path(os.environ.get("HMC_FOLDER", Path.home() / "mne_data" / "hmc-sleep-staging"))
URL = "https://physionet.org/files/hmc-sleep-staging/1.1/"
MIRROR = "https://physionet-open.s3.amazonaws.com/hmc-sleep-staging/1.1/"
NIGHTS = [f"SN{i:03d}" for i in range(1, 155) if i not in (14, 64, 135)]


def benchmark_split():
    """NeuralBench's train / val / test nights.

    Meta pretrained on this dataset and held out only these test nights, so any other
    split would test the model on people it has already seen.
    """
    import pandas as pd
    from neuralset.events.transforms.splitting import SklearnSplit

    events = pd.DataFrame(dict(type="SleepStage", start=0.0, duration=EPOCH, timeline=NIGHTS,
                               subject=[f"Alvarez2022Haaglanden/{n}" for n in NIGHTS]))
    split = SklearnSplit(split_by="subject", valid_split_ratio=0.2, test_split_ratio=0.2,
                         valid_random_state=33, test_random_state=33)._run(events)
    return {k: sorted(split.timeline[split.split == k]) for k in ("train", "val", "test")}


def _piece(url, first, last, tries=8):
    """Bytes ``first`` to ``last`` of a file, retried: single connections often stall."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(request, timeout=30) as reply:
                data = reply.read()
            if len(data) == last - first + 1:
                return data
        except OSError:
            pass
        time.sleep(min(2**attempt, 20))
    raise OSError(f"{url}: bytes {first}-{last} failed {tries} times")


def download(nights, connections=16, piece=4_000_000):
    """Recordings and scorings from PhysioNet's public Amazon copy, in parallel pieces.

    Each file is checked against the SHA-256 listed on physionet.org. Finished files are
    skipped, so an interrupted download can simply be run again.
    """
    FOLDER.mkdir(parents=True, exist_ok=True)
    names = [f"{n}{end}" for n in nights for end in (".edf", "_sleepscoring.edf")]
    names = [n for n in names if not (FOLDER / n).exists()]
    if not names:
        return
    sums = FOLDER / "SHA256SUMS.txt"
    if not sums.exists():
        sums.write_bytes(urllib.request.urlopen(URL + sums.name, timeout=120).read())
    expected = {name: digest for digest, name in re.findall(r"(\w{64}) +(\S+)", sums.read_text())}
    with ThreadPoolExecutor(connections) as pool:
        for name in names:
            began, url = time.time(), f"{MIRROR}recordings/{name}"
            head = urllib.request.Request(url, method="HEAD")
            size = int(urllib.request.urlopen(head, timeout=60).headers["Content-Length"])
            starts = range(0, size, piece)
            data = b"".join(pool.map(lambda s: _piece(url, s, min(s + piece, size) - 1), starts))
            if hashlib.sha256(data).hexdigest() != expected[f"recordings/{name}"]:
                raise OSError(f"{name}: checksum mismatch")
            part = FOLDER / f"{name}.part"
            part.write_bytes(data)
            part.replace(FOLDER / name)
            print(f"{name} {size / 1e6:.0f} MB in {time.time() - began:.0f} s", flush=True)


def crop_wake(starts, labels, minutes=30):
    """Keep at most ``minutes`` of wake before the first and after the last sleep."""
    asleep = np.flatnonzero(labels != 0)
    if not len(asleep):
        return starts, labels
    margin = minutes * 60
    keep = (starts >= starts[asleep[0]] - margin) & (starts <= starts[asleep[-1]] + margin)
    return starts[keep], labels[keep]


def load_night(night):
    """The four EEG channels (mne Raw), the start of each scored epoch (s), its stage."""
    import mne
    from neuralfetch.studies.alvarez2022haaglanden import Alvarez2022Haaglanden

    raw = mne.io.read_raw_edf(FOLDER / f"{night}.edf", verbose="ERROR")
    raw = Alvarez2022Haaglanden._fix_channels(raw).pick(CHANNELS)
    starts, labels = [], []
    for note in mne.read_annotations(FOLDER / f"{night}_sleepscoring.edf"):
        stage = note["description"].removeprefix("Sleep stage ").replace("N4", "N3")
        if stage in STAGES:
            for i in range(int(note["duration"] // EPOCH)):
                starts.append(note["onset"] + i * EPOCH)
                labels.append(STAGES.index(stage))
    starts, labels = np.array(starts), np.array(labels)
    inside = starts + EPOCH <= raw.times[-1]
    starts, labels = crop_wake(starts[inside], labels[inside])
    return raw, starts, labels

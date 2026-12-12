# Brain projects

Three projects on Meta's frozen [Universal Brain Model](https://github.com/facebookresearch/universal-brain)
(weights: CC BY-NC 4.0, non-commercial; not for diagnosis).

1. **Two devices** (`p1_two_devices/`): done
2. Sleep staging with fewer channels: planned
3. Finding the image a person saw: planned

`core/` is shared: data, frozen encoder with a disk cache, splits, classifier.

## Project 1: what do EEG and MEG reveal about a stimulus?

MNE sample dataset: one person, 289 trials, 4 stimuli (left/right tone, left/right
checkerboard). 1 s of signal per trial, a ridge classifier on top. Chance is 25%.

**Reproduction.** Raw-signal scores equal Meta's tutorial on all 6 tests; the tiny model's
are within 2.1 points (`results/reproduce.json`).

**Our experiment** (`results/experiments.png`), scored on contiguous blocks with a gap,
because 1 s windows of neighbouring trials overlap:

| Accuracy, % | Signal, 50 ms bins | Meta model (tiny) |
|---|--:|--:|
| EEG, 10 examples per class | 38.7 | 53.9 |
| EEG, all examples | 75.8 | 76.5 |
| MEG, 10 examples per class | 64.3 | 69.3 |
| MEG, all examples | 91.0 | 93.1 |

- The model helps most when labelled examples are scarce. With all of them, simple
  averaging nearly catches up on EEG (0.7 points is about 2 trials).
- EEG loses little from 60 to 16 electrodes (76.5 to 72.5 with the model).

**Limits.** One participant, so nothing here says how it works across people. Ranges come
from 5 random layouts or draws on the same trials and are not confidence intervals.

## Run

From this folder, in PowerShell:

    $env:PYTHONPATH = "."
    $py = "$env:USERPROFILE\.venvs\universal-brain\Scripts\python.exe"
    & $py -m pytest -q tests
    & $py p1_two_devices\reproduce.py
    & $py p1_two_devices\experiments.py
    & $py p1_two_devices\plot.py

Environment: Python 3.12, `uv pip install --torch-backend=auto universal-brain==0.1.1 scikit-learn matplotlib pytest`.
On Windows, `core/features.py` turns off Flash Attention, which PyTorch lacks there.

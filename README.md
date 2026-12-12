# Brain projects

**What can a pretrained "brain model" read from a recording, and when is it worth using?**

Three projects on Meta's frozen [Universal Brain Model](https://github.com/facebookresearch/universal-brain),
from easy to hard. They share one codebase and run on a laptop.

| | Project | Status |
|---|---|---|
| 1 | [Two devices](#project-1-two-devices-one-model): which sound or pattern did the person get, from EEG or MEG? | **Done** |
| 2 | Sleep staging: how few EEG channels and labelled nights are enough? | In progress |
| 3 | Image search: which picture was the person looking at? | Planned |

---

## Project 1: two devices, one model

> **Main finding.** The model helps most when labelled examples are scarce: **+15 points**
> on EEG with 10 examples per class. With all the examples, simply averaging the signal
> does almost as well (+0.7 points).

![Accuracy of the Meta model, the averaged signal and the raw signal, for EEG and MEG, as sensors and training examples are removed](p1_two_devices/results/experiments.png)

| Four-way accuracy (chance: 25%) | Averaged signal | Meta model (tiny) | Gain, points |
|---|--:|--:|--:|
| EEG, 10 examples per class | 38.7% | **53.9%** | **+15.2** |
| EEG, all examples | 75.8% | 76.5% | +0.7 |
| MEG, 10 examples per class | 64.3% | **69.3%** | **+5.0** |
| MEG, all examples | 91.0% | 93.1% | +2.1 |

### The experiment

One person hears a tone in the left or right ear, or sees a checkerboard on the left or
right, 289 times in all. EEG (60 electrodes) and MEG (306 sensors) record at the same
time. From the one second after each stimulus, we decode which of the four it was.

![Scalp maps of the average EEG and MEG response to each of the four stimuli](p1_two_devices/results/responses.png)

*The average response to each stimulus, at its strongest moment between 50 and 250 ms.
The checkerboard responses are lopsided towards the back of the head, on the side opposite
the pattern. The two tones look much more alike, above all on EEG. Head outlines are schematic.*

### What gets confused

![Confusion tables for EEG and MEG, from the averaged signal and from the Meta model](p1_two_devices/results/confusions.png)

*Each row: of the trials with that stimulus, the percentage decoded as each of the four.*

- **Sound or sight is the easy part.** From MEG, the model never took a tone for a
  checkerboard or the reverse. All 20 of its mistakes were about the side.
- **Left or right ear is the hard part on EEG**, as the maps suggest: about a quarter of
  tones are given to the wrong ear.

### Other results

- **Fewer electrodes cost little at first.** With the model, going from 60 EEG electrodes to
  16 lowers accuracy from 76.5% to 72.5%. Two electrodes still give about 50%.
- **EEG or MEG?** With 8 sensors or fewer EEG did better here; from 32 up, MEG did.
- **It reproduces Meta's tutorial.** Raw-signal scores match on all 6 tests, and the
  model's are within 2.1 points ([numbers](p1_two_devices/results/reproduce.json)).

### How it works

```mermaid
flowchart LR
    A[Recording] --> B[Meta's<br>preprocessing]
    B --> C[Keep some<br>sensors]
    C --> D[Frozen model<br>5.3M parameters]
    C --> E[Average in<br>50 ms steps]
    D --> F[Same linear<br>classifier]
    E --> F
    F --> G[Score on separate<br>stretches of time]
```

Three choices keep the comparison fair:

1. **No overlap between training and test.** Stimuli come about every 0.75 s but windows
   last 1 s, so shuffled trials would share signal. We test on separate stretches, with a gap.
2. **A baseline that tries.** Averaging in 50 ms steps removes noise with no pretraining.
   Against the raw signal alone, the model would look better than it is.
3. **Sensors are removed before the model**, which mixes information across them, and are
   chosen by position only, never by how well they decode.

### Limits

One person and 289 trials: this says nothing about how well it works across people. The
bands in the first figure are the range over 5 random sensor layouts or training draws on
the same trials, not confidence intervals. A gain of 0.7 points is about 2 trials.

---

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The data (1.6 GB) and the model
(200 MB) download on first use. In PowerShell, from this folder:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=auto universal-brain==0.1.1 scikit-learn matplotlib pytest
$env:PYTHONPATH = "."
.venv\Scripts\python.exe -m pytest -q tests
.venv\Scripts\python.exe p1_two_devices\reproduce.py     # Meta's tutorial scores
.venv\Scripts\python.exe p1_two_devices\experiments.py   # fewer sensors, fewer examples
.venv\Scripts\python.exe p1_two_devices\plot.py          # first figure
.venv\Scripts\python.exe p1_two_devices\figures.py       # the other two
```

On Windows, PyTorch has no Flash Attention, which the model picks on recent GPUs and then
crashes. [`core/features.py`](core/features.py) switches it to its standard attention.

## Credits

- Model: Banville et al., 2026, *Universal Brain Model* (Meta FAIR). Weights are
  CC BY-NC 4.0: non-commercial use only, and not for diagnosis.
- Data: the [MNE sample dataset](https://mne.tools/stable/documentation/datasets.html#sample).

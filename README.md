# Brain projects

Can a computer tell what a person heard or saw, just from their brain activity?
These three projects try it with a free AI model from Meta, on an ordinary laptop.

| | Project | Question | Status |
|---|---|---|---|
| 1 | [Sounds and patterns](#project-1-sounds-and-patterns) | Which sound or pattern did the person get? | **Done** |
| 2 | Sleep stages | How little equipment do you need to track sleep? | In progress |
| 3 | Image search | Which picture was the person looking at? | Planned |

---

# Project 1: sounds and patterns

**In one line:** Meta's model helps a lot when you have few examples to learn from, and
only a little when you have plenty.

## First, what does the data look like?

One person sat still for about **4 and a half minutes** while sounds and pictures came one
after another, roughly every 0.7 seconds. Each time, it was one of four things:

| What happened | Times |
|---|--:|
| 🔊 Tone in the **left** ear | 72 |
| 🔊 Tone in the **right** ear | 73 |
| 🏁 Checkerboard on the **left** | 73 |
| 🏁 Checkerboard on the **right** | 71 |
| **Total** | **289** |

Two devices recorded the person's brain the whole time:

- **EEG:** 60 electrodes on the scalp, measuring electrical activity
- **MEG:** a large scanner with 306 sensors around the head, measuring magnetic fields

Here are 5 seconds of the real recording:

![Five seconds of EEG and MEG signals, with a coloured line at each tone or checkerboard and one shaded second](p1_two_devices/results/data.png)

*Each grey line is one sensor. Each coloured line is the moment something was played or
shown. The sharp spikes about once a second in MEG are most likely the heartbeat.*

**One example** is the second after a coloured line, like the shaded part. The computer gets
only the grey lines and has to say what the coloured line was:

| One example | |
|---|---|
| **Input** | 1 second of signal: 200 readings from each sensor |
| **Answer** | left tone, right tone, left checkerboard or right checkerboard |

You can't see the answer by eye, because the brain's reaction is buried in other activity.
Averaging about 70 examples of the same kind brings it out:

![Head maps of the average EEG and MEG response to each of the four stimuli](p1_two_devices/results/responses.png)

*Each circle is a head seen from above, nose at the top. Red and blue are opposite signs of
the signal. The checkerboards show up at the back of the head, on the opposite side. The two
tones look almost the same on EEG, so they should be harder to tell apart.*

The computer has no such help: it must answer from **one** example at a time.

## Situation

Labelled examples like these are slow and costly to collect. Meta released an AI model that
had already learned from a huge number of other brain recordings. The promise is that it
needs fewer new examples. We wanted to see if that holds up.

## Task

From **one second** of brain activity, guess which of the four things happened. Guessing at
random gets 25% right.

Then answer three questions:

1. Does Meta's model beat a simple method?
2. What happens with fewer examples to learn from?
3. What happens with fewer sensors?

## Action

```mermaid
flowchart LR
    A[1 second of<br>brain activity] --> B[Meta's model]
    A --> C[Simple method:<br>average the signal]
    B --> D[Same small<br>classifier]
    C --> D
    D --> E[Guess: which<br>of the four?]
```

1. **Checked our setup first.** We repeated Meta's own tutorial. The simple scores matched
   on all 6 tests, and the model's were within 2.1 points.
2. **Compared fairly.** Both methods feed the same small classifier, so any difference comes
   from the model.
3. **Kept the test honest.** We tested on parts of the recording that were kept apart from
   the training parts.
4. **Made it harder step by step,** by taking away examples, then sensors.

## Result

### The model helps most when examples are few

| Correct guesses (chance: 25%) | Simple method | Meta's model | Gain, points |
|---|--:|--:|--:|
| EEG, 10 examples of each | 38.7% | **53.9%** | **+15.2** |
| EEG, all examples | 75.8% | 76.5% | +0.7 |
| MEG, 10 examples of each | 64.3% | **69.3%** | **+5.0** |
| MEG, all examples | 91.0% | 93.1% | +2.1 |

![Accuracy of Meta's model, the averaged signal and the raw signal as sensors and examples are removed](p1_two_devices/results/experiments.png)

*Higher is better. Blue is Meta's model and orange is the simple method. On the right, blue
is well ahead when there are few examples, and the gap closes as examples are added.*

### You can drop many electrodes

Going from 60 EEG electrodes to 16 only lowers the model's score from 76.5% to 72.5%. Even
2 electrodes give about 50%, twice as good as chance.

### Left or right is harder than sound or sight

![Tables of which stimuli get mistaken for which, for EEG and MEG](p1_two_devices/results/confusions.png)

*Read along a row: when this happened, how often was each answer given? Dark squares on the
diagonal are correct guesses.*

With MEG, the model never mixed up a sound and a pattern. All 20 of its mistakes were left
against right.

### What this does not show

It is **one person** and 289 trials, so we can't say how well it works on other people. A
gain of 0.7 points is only about 2 trials. Project 2 tests people the model has never seen.

---

<details>
<summary><b>Run it yourself</b></summary>

<br>

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The recording (1.6 GB) and the
model (200 MB) download on first use. In PowerShell, from this folder:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=auto universal-brain==0.1.1 scikit-learn matplotlib pytest
$env:PYTHONPATH = "."
.venv\Scripts\python.exe p1_two_devices\reproduce.py     # repeat Meta's tutorial
.venv\Scripts\python.exe p1_two_devices\experiments.py   # fewer sensors, fewer examples
.venv\Scripts\python.exe p1_two_devices\plot.py          # accuracy chart
.venv\Scripts\python.exe p1_two_devices\figures.py       # head maps and mistake tables
.venv\Scripts\python.exe p1_two_devices\data_figure.py   # the 5 seconds of recording
.venv\Scripts\python.exe -m pytest -q tests              # checks
```

</details>

<details>
<summary><b>Technical details</b></summary>

<br>

- **Model:** Universal Brain Model, tiny (5.3M parameters), frozen. The classifier is ridge
  regression, its strength chosen inside the training data.
- **Simple method:** the signal averaged in 50 ms steps. The chart also shows the raw signal.
- **Splits:** 5 separate stretches of the recording, dropping 2 trials on each side. Trials
  come about every 0.7 s but windows last 1 s, so shuffled trials would share signal.
- **Fewer sensors:** removed before the model, which mixes sensors together. Chosen to spread
  over the head, never by how well they decode.
- **Shaded bands:** lowest to highest over 5 random sensor layouts or sets of examples, on
  the same trials. They are not confidence intervals.
- **Head maps:** strongest moment between 50 and 250 ms. Head outlines are schematic.
- **Windows:** PyTorch has no Flash Attention there, and the model crashes on recent GPUs.
  [`core/features.py`](core/features.py) switches it to standard attention.

</details>

## Credits

- **Model:** [Universal Brain Model](https://github.com/facebookresearch/universal-brain),
  Banville et al., 2026 (Meta FAIR). The weights are for non-commercial use only
  (CC BY-NC 4.0), and the model is not for diagnosis.
- **Recording:** the [MNE sample dataset](https://mne.tools/stable/documentation/datasets.html#sample).

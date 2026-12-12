# Brain projects

Can a computer tell what a person heard or saw, or how deeply they sleep, just from their
brain activity?
These three projects try it with a free AI model from Meta, on an ordinary laptop.

| | Project | Question | Status |
|---|---|---|---|
| 1 | [Sounds and patterns](#project-1-sounds-and-patterns) | Which sound or pattern did the person get? | **Done** |
| 2 | [Sleep stages](#project-2-sleep-stages) | How little equipment do you need to track sleep? | **Done** |
| 3 | Image search | Which picture was the person looking at? | In progress |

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

# Project 2: sleep stages

**In one line:** with 10 labelled nights, Meta's model beat a simple method that had 90.

## First, what does the data look like?

**151 people** each slept one night in a Dutch hospital's sleep centre, with 4 electrodes on
the scalp. An expert then went through every night and gave each **30 seconds** one of five
labels:

| Stage | What it is |
|---|---|
| **Awake** | Before, after and between sleep |
| **Light (N1)** | Drifting off. Short and easy to miss |
| **Medium (N2)** | Ordinary sleep, the biggest part of the night |
| **Deep (N3)** | Slow, tall brain waves |
| **Dream (REM)** | When most vivid dreams happen |

Here is one person's night, and what their brain signal looks like in each stage:

![One night of expert sleep stages, and 15 seconds of brain signal from each of the five stages](p2_sleep/results/data.png)

*Top: the person moves up and down between stages all night. Bottom: deep sleep is easy to
see, but awake, light and dream sleep look alike. This night was picked because it has plenty
of every stage.*

| One example | |
|---|---|
| **Input** | 30 seconds of signal from up to 4 electrodes |
| **Answer** | awake, light, medium, deep or dream |

In total there are about **136,000** examples.

## Situation

Labelling a night by hand is slow, skilled work, and a night in a sleep centre is a lot of
equipment for one person. Needing fewer labelled nights and fewer electrodes would make sleep
tracking much easier.

## Task

Give each 30 seconds its sleep stage, for **people the computer has never seen**. Guessing
gets 20%.

Then answer three questions:

1. Does Meta's model beat a simple method?
2. How many labelled nights does each one need?
3. What happens with one electrode instead of four?

## Action

```mermaid
flowchart LR
    A[30 seconds of<br>brain activity] --> B[Meta's model]
    A --> C[Simple method:<br>strength of slow<br>and fast waves]
    B --> D[Same small<br>classifier]
    C --> D
    D --> E[Guess: which of<br>the five stages?]
```

1. **Split the people into three groups:** 90 to learn from, 30 to choose settings, and 31
   for the final test. The 31 are people Meta also kept out of the model's own training.
2. **Compared fairly.** Both methods use the same classifier, and both got their settings
   chosen the same way.
3. **Tested at the end.** Settings were locked before the 31 test people were scored.
4. **Made it harder step by step,** by taking away labelled nights, then electrodes.

Scores are **balanced accuracy**: every stage counts equally, so a method can't do well just by
guessing the most common one.

## Result

### The model wins on new people

| 31 new people (chance: 20%) | Simple method | Meta's model | Gain, points |
|---|--:|--:|--:|
| 1 labelled night | 52.7% | **58.5%** | **+5.8** |
| 10 labelled nights | 64.9% | **71.8%** | **+7.0** |
| 90 labelled nights | 67.4% | **75.6%** | **+8.2** |
| 90 nights, best single electrode* | 62.7% | **71.7%** | **+9.0** |

Scores for 1 and 10 nights are averages over 5 random picks of nights. With 90 nights, the
model did better for **29 of the 31 people**.

<sub>*The electrode with the highest model score on the test people, so slightly flattering.
The other three scored 67.9% to 70.4%.</sub>

![Scores of both methods as labelled nights and electrodes are taken away](p2_sleep/results/scores.png)

*Higher is better on the left, further right is better on the right. Blue is Meta's model and
orange is the simple method.*

### Ten nights did more than ninety

With only **10** labelled nights, the model scored 71.8%. The simple method reached 67.4% with
all **90**. With 3 nights, the model was about level with it (66.2%).

### One electrode is not far behind four

Going from 4 electrodes to 1 cost the model 4 to 8 points. Even so, every single electrode with
the model scored at least about as well as all four with the simple method.

### Light sleep is the hard one

![Tables of which sleep stages get mistaken for which, for both methods](p2_sleep/results/mistakes.png)

*Read along a row: when the expert said this, how often did the computer give each answer?
Dark squares on the diagonal are matches.*

The model gets deep sleep right 89% of the time, but light sleep only 52%. Light sleep is
mostly mistaken for its neighbours: awake, medium and dream.

### What a typical night looks like

![One test night as labelled by the expert and by the model](p2_sleep/results/one_night.png)

*The test person with the middle score, neither best nor worst. The model follows the shape of
the night but jumps about more, because it judges each 30 seconds on its own.*

### What this does not show

- **Not a wearable.** The single electrodes are hospital ones, put on by staff. A headband or
  watch at home would have a messier signal.
- **Not for live use.** Both methods first adjust to the person using their whole night.
- **Not the same for everyone.** Scores ranged from 50% to 84% between people.
- **Not the best possible.** The simple method is deliberately simple, and this is Meta's
  second-smallest model. Meta reports 79% on these 31 nights with its own setup.
- **Not medical advice.** The model is not meant for diagnosis.

---

<details>
<summary><b>Run it yourself</b></summary>

<br>

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Project 1's recording (1.6 GB) and
the model (200 MB) download on first use. Project 2 needs 16 GB more. In PowerShell, from this folder:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=auto universal-brain==0.1.1 scikit-learn matplotlib pytest
$env:PYTHONPATH = "."

# Project 1
.venv\Scripts\python.exe p1_two_devices\reproduce.py     # repeat Meta's tutorial
.venv\Scripts\python.exe p1_two_devices\experiments.py   # fewer sensors, fewer examples
.venv\Scripts\python.exe p1_two_devices\plot.py          # accuracy chart
.venv\Scripts\python.exe p1_two_devices\figures.py       # head maps and mistake tables
.venv\Scripts\python.exe p1_two_devices\data_figure.py   # the 5 seconds of recording

# Project 2
.venv\Scripts\python.exe p2_sleep\download.py            # 151 nights; safe to stop and rerun
.venv\Scripts\python.exe p2_sleep\process.py             # run the model (about an hour)
.venv\Scripts\python.exe p2_sleep\experiments.py choose  # pick settings on 30 people
.venv\Scripts\python.exe p2_sleep\experiments.py test    # score them on the other 31
.venv\Scripts\python.exe p2_sleep\figures.py             # all charts

.venv\Scripts\python.exe -m pytest -q tests              # checks
```

</details>

<details>
<summary><b>Technical details</b></summary>

<br>

**Project 1**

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

**Project 2**

- **Data:** 4 EEG channels (F4, C4, O2, C3, each against the opposite mastoid). Wake is cut to
  30 minutes before and after sleep, as in Meta's benchmark.
- **People:** NeuralBench's own split, 90 / 30 / 31. Meta pretrained on this dataset without
  its labels, and held out only those 31, so any other split would be unfair.
- **Model features:** the frozen tiny model's output, averaged over 30 seconds for each channel,
  with or without its standard deviation. Channels are removed before the model.
- **Simple method:** log power in 5 bands (delta, theta, alpha, sigma, beta) for each channel.
- **Classifier:** class-balanced logistic regression. Its strength, the features, and scaling per
  night or overall were chosen on the 30 validation people, separately for each method and test.
  So even the "1 labelled night" scores used 30 labelled nights to pick settings.
- **Uncertainty:** with 90 nights the gain is 8.2 points, 95% interval 6.4 to 10.0 (resampling
  the 31 people). The model with 10 nights against the simple method with 90: +4.4, 3.3 to 5.7.
- **Both together:** adding the simple features to the model gives 76.0%, 0.4 points more.
- **All scores:** [`test.json`](p2_sleep/results/test.json) and
  [`validation.json`](p2_sleep/results/validation.json).

**Both**

- **Windows:** PyTorch has no Flash Attention there, and the model crashes on recent GPUs.
  [`core/features.py`](core/features.py) switches it to standard attention.

</details>

## Credits

- **Model:** [Universal Brain Model](https://github.com/facebookresearch/universal-brain),
  Banville et al., 2026 (Meta FAIR). The weights are for non-commercial use only
  (CC BY-NC 4.0), and the model is not for diagnosis.
- **Project 1 recording:** the [MNE sample dataset](https://mne.tools/stable/documentation/datasets.html#sample).
- **Project 2 recordings:** [Haaglanden Medisch Centrum sleep staging database](https://physionet.org/content/hmc-sleep-staging/1.1/),
  Alvarez-Estevez and Rijsman, PhysioNet (CC BY 4.0).

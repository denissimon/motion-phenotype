# motion-phenotype

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Transformer-based human activity recognition from smartphone accelerometer data - the activity-recognition core of remote patient monitoring (objective activity monitoring / digital phenotyping).**

PyTorch · Polars · FastAPI

<p align="center">
  <img src="docs/assets/console.png" alt="The console on subject 15" />
  <br/>
  <sub>The console on subject 15</sub>
</p>

Raw smartphone accelerometer streams go in, and a transformer classifies what the wearer was doing, window by window, for people it has never seen - the deployment requirement in medicine, because the next patient is always a new one. Built end to end on a public dataset: data engineering → feature engineering → model → training → evaluation on unseen subjects → inference console.

*About the name.* A phenotype is the set of an individual's observable traits; the **motion phenotype** is the part of it that can be read from motion sensors - how a person moves through the day. This repository builds the model that reads it.

The transformer is one stage of a longer pipeline: ingestion of messy sensor streams, sliding-window feature engineering, subject-wise evaluation against a control model, and a clinician-facing console with an activity timeline. The model can be swapped; the stages around it are what carry over to other sensors, label sets and specialties.

> **Not a medical device.** This is a research prototype trained on healthy volunteers' public data. See [Limitations](#limitations-and-the-path-to-clinical-use) and [v2 list](#v2-ideas).

## Why activity recognition matters in medicine

Clinicians routinely need to know how much, and how, a patient actually moves: whether there is progress in rehabilitation after surgery, whether a post-surgical patient is walking as prescribed, whether a cardiac-rehab programme is being followed, whether an elderly patient's mobility is declining. Self-report is unreliable - patients introduce retrospective distortions, overestimate exercise, forget sedentary time, and cannot log anything at sensor rates.

**Objective activity monitoring** (a core component of *digital phenotyping*) replaces subjective self-report questionnaires and the diary with sensors - continuous, objective real-world data: a phone or wearable records motion continuously, and a model turns the raw signal into an activity timeline the clinician can read - what happened, when, for how long - and use as context for other measurements (a heart rate of 120 is normal while jogging and alarming while sitting).

The approach is used, or actively being adopted, across:

- **neurorehabilitation** (stroke, spinal-cord injury: mobility recovery, adherence)
- **neurology and movement disorders** (Parkinson's disease monitoring, gait analysis)
- **cardiac rehabilitation and cardiology** (activity dose, heart-rate or Holter-rhythm response in context)
- **orthopaedics** (post-arthroplasty recovery, stair negotiation as a milestone)
- **geriatrics** (frailty, fall risk, fall detection, decline detection)
- **psychiatry and mental health** (activity and circadian patterns as digital biomarkers)
- **sleep medicine** (actigraphy, the oldest clinical use of the idea)
- **clinical trials** (accelerometer-derived digital endpoints)
- **assistive devices** (locomotion-mode recognition for exoskeleton and prosthesis control)

Each specialty brings its own sensors, label taxonomy, features and models (those are domain work). What generalizes is the **pipeline**: ingesting messy sensor streams, windowing, subject-wise validation, a sequence model, and a serving layer. That reusable core is what this repository demonstrates, on a public dataset, so that anyone can reproduce it.

## A practical scenario

A patient in a rehabilitation programme carries a smartphone, or wears a small sensor, through an ordinary day. The device records motion continuously, nobody has to write anything down. At the next visit, or remotely, the clinician receives the raw sensor dump and runs this pipeline.

Minutes later they have an **objective picture of the day**: which activities occurred, when, and for how long - walking bouts, stairs climbed, time spent sitting and standing - with no reliance on the patient's memory or accuracy of reporting.

The same timeline becomes context for any other signal recorded alongside it. With a heart-rate sensor, the clinician can compare heart readings against activity at any moment of the day: 120 bpm while jogging is normal; 120 bpm while sitting is a finding. During Holter ECG monitoring, the clinician gain an objective behavioral timeline to contextualize arrhythmias and cardiac events. The heart is only one example. In neurorehabilitation after a stroke or a spinal-cord injury, the same timeline shows whether a patient actually walks at home between therapy sessions, how long the walking bouts last and how they change week by week - the objective counterpart of the therapist's clinical scales, and a direct measure of adherence to a home exercise programme. The same construction also serves an exoskeleton controller that must know whether its wearer is on level ground or on stairs, or a fall-risk assessment built on gait quality.

## The clinician's workflow, mapped onto this repository

| Scenario step | In practice | In this repository |
|---|---|---|
| Raw sensor dump | messy text, gaps, device clocks, malformed records | `src/etl.py` - repair, typing, provenance, gap-aware ordering |
| Cut the stream into analyzable units | 10-second windows that never cross a recording gap | `src/features.py` - segmentation, sliding windows |
| Classify each unit | one activity + class probabilities per window | `src/model.py`, `models/model.pt` |
| "What happened during the day, and for how long" | per-window labels → activity timeline, durations, bouts | `app/main.py` - aggregation over predictions: a new window starts every 5 s, so time per activity is a window count × 5 s |
| Doctor-facing view | prediction, probabilities, timeline, metrics, the ability to correlate/compare with heart rate or other data at any time of day | FastAPI console in `app/`, shown under [Inference console](#inference-console) |

## Pipeline

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="HAR end-to-end pipeline architecture" width="100%">
</p>

Every stage writes a machine-readable report next to its output (`etl_report.json`, `features_meta.json`, `training_report.json`) and re-asserts the previous stage's contract on load.

## Dataset: WISDM v1.1

| | |
|---|---|
| Source | WISDM Lab, Fordham University - [dataset page](https://www.cis.fordham.edu/wisdm/dataset.php), [paper](https://www.cis.fordham.edu/wisdm/includes/files/sensorKDD-2010.pdf) |
| Citation | Kwapisz, Weiss & Moore (2010), *Activity Recognition using Cell Phone Accelerometers*, SIGKDD Explorations 12(2) |
| Content | 36 volunteers, Android phone in the front trouser pocket, tri-axial accelerometer at 20 Hz, gravity included, sensor clips at ±2 g |
| Size | 1,098,210 raw lines → 1,098,208 clean rows (measured; the paper quotes 1,098,207) |
| Classes | Downstairs 9.1%, Jogging 31.2%, Sitting 5.5%, Standing 4.4%, Upstairs 11.2%, Walking 38.6% |
| Download | checksum-pinned GitHub mirror (see `src/config.py`); the file is also archived in `archive/` as an offline fallback |

The raw file is a genuine data-engineering exercise: `;`-terminated records with several records glued onto single lines, 11,733 records with a trailing comma that naive parsers drop, one unparseable value, 12,845 zero timestamps and 54,372 timestamp collisions (rows sharing a timestamp with another row of the same subject and activity). `src/etl.py` repairs what is recoverable, drops what is not, and refuses to continue unless the result matches an exact, checksum-gated contract (`EXPECTED_CLEAN_ROWS`).

## Model

The model used is an encoder-only transformer over 10-second windows (200 samples × 3 axes) with a stats-fusion head.

```
input window                          # [batch, 200, 3]  z-scored, train-only
  ├─ Linear 3→64                      # [batch, 200, 64]
  │  + sinusoidal positional encoding # [batch, 200, 64] (buffer, 0 parameters)
  │  3 × TransformerEncoderLayer      # [batch, 200, 64] pre-norm, 4 heads, GELU
  │  LayerNorm                        # [batch, 200, 64]
  │  mean-pool over time              # [batch, 64]      learned summary
  └─ mean/std/min/max per channel     # [batch, 12]      fixed statistics
     standardized with train values   # [batch, 12]      (the baseline's inputs)
  concat                              # [batch, 76]
  Dropout + Linear 76→6               # [batch, 6]       logits
```
  
```mermaid
flowchart TB
    IN["input window<br>batch x 200 x 3<br>z-scored with train-only values"]

    IN --> PROJ["input_projection<br>Linear 3 to 64<br>256 params"]
    PROJ --> PE["positional_encoding<br>sinusoidal buffer<br>0 params"]
    PE --> DO["embedding_dropout<br>0 params"]
    DO --> L0

    subgraph ENC["encoder · 3 layers + closing norm · 100,544 params"]
        direction TB
        L0["TransformerEncoderLayer 0<br>33,472"]
        L1["TransformerEncoderLayer 1<br>33,472"]
        L2["TransformerEncoderLayer 2<br>33,472"]
        LN["encoder.norm<br>LayerNorm 64<br>128"]
        L0 --> L1 --> L2 --> LN
    end

    LN --> POOL["mean-pool over time<br>batch x 64<br>learned summary"]
    IN --> ST["window_stats<br>mean / std / min / max per axis<br>batch x 12<br>fixed summary, no parameters"]
    ST --> STD["standardize<br>stats_mean, stats_std buffers"]

    POOL --> CAT["concat<br>batch x 76"]
    STD --> CAT
    CAT --> HEAD["head<br>Dropout + Linear 76 to 6<br>462 params"]
    HEAD --> OUT["logits<br>batch x 6"]
```

<p align="center">
  <br>
  <sub>HARTransformer architecture</sub>
</p>

See [`docs/models.md`](docs/models.md) for details (feature engineering, model architecture, training, experiments, etc.).

## Results

Subjects are split 24 / 6 / 6 (train / val / test); windows never cross subjects, so every number below is measured on people the model never trained on.

| Run | Configuration | Params | Val macro-F1 | Test macro-F1 |
|---|---|---:|---:|---:|
| control | logistic regression on the 12 window statistics | 78 | 0.8039 | 0.8101 |
| A | run C at half size: model dimension 48, 2 layers, FFN 96 | 38,574 | 0.7712 | 0.7855 |
| B | run C plus a fourth channel, \|a\| = sqrt(x²+y²+z²) | 101,350 | 0.8620 | 0.7526 |
| **C** | **the shipped model - `models/model.pt`** | 101,262 | **0.8094** | **0.8235** |

Run C leads the control on both splits, by 0.006 on validation and 0.013 on test.

**`models/model.pt`.** The committed checkpoint carries the trained weights of run C as recorded in `models/training_report.json`, transplanted into the production checkpoint format (weights, config, normalization statistics, channel names, class names, control, training history) and re-verified through `src/model.py` to reproduce the 0.8094 validation score. `python -m src.train` retrains the same configuration from scratch; a fresh run reproduces the setup, not the exact numbers.

## Inference console

`app/main.py` puts the shipped model behind an HTTP API and serves one page that reads it. Pick one of the six held-out subjects and the page shows their recording as the model saw it: an activity timeline, time and bouts per activity, and for any window the class probabilities next to the raw signal.

```bash
python -m app.main            # http://127.0.0.1:8000
```

| Endpoint | Returns |
|---|---|
| `POST /predict` | label, confidence and the six class probabilities for one raw window: 200 samples per axis in m/s² |
| `GET /subjects` | the six held-out subjects and the length of each recording |
| `GET /subjects/{user_id}/timeline` | predicted and true label of every window; time and bouts per activity |
| `GET /subjects/{user_id}/windows/{window_index}` | the raw samples of one window, in the shape `/predict` accepts |
| `GET /model`, `GET /healthz` | model version and backend; liveness |

When a window is selected it fetches the raw samples and posts them to `/predict`, which from a terminal is:

```bash
curl -s localhost:8000/subjects/15/windows/23 \
  | curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @-
# abbreviated: {"label":"Jogging","confidence":0.8589,"proba":{"Downstairs":0.0041, ..., "Walking":0.0048},
#               "model_backend":"torch","model_version":"2026-09-08T15:16:09+00:00","latency_ms":2.8}
```

That is the window selected in the console screenshot above (the page counts windows from 1): predicted Jogging, true Jogging.

A window is 10 s long and a new one starts every 5 s (50% overlap), so each prediction accounts for the 5 s step since the previous window. Total duration per activity is therefore calculated as window_count × 5 s. A bout is an uninterrupted stretch of a single activity (e.g., Walking, Sitting, Standing) that ends whenever the label changes or the recording breaks. Consecutive windows belong to the same bout only if they share the same label and their start rows are less than one window apart; anything else marks a break in the timeline (a pause, a new activity block, or the next subject).

"Time and bouts per activity" section in the console: cumulative time per activity remains robust against isolated single-window errors, whereas bout counts are sensitive to "flickering" predictions because a single misclassified window splits one continuous bout into two (see temporal smoothing in [v2 list](#v2-ideas)).

Only the test subjects are shown. They are the people the model never saw in training, and their recordings carry labels, which is what lets the console put the model's answer next to the truth.

This interactive clinician inference console thus bridges the gap between raw model outputs and actionable clinical interpretation, and it is designed as a **clinical decision support (CDS)** prototype: one timeline lane per activity with the model's predictions drawn, statistical summary (a table of time and bouts per activity), chronological window-level audit table, the selected window's class probabilities and raw triaxial signal plot.

## Deployment flexibility

The system is engineered as a standalone core for remote patient monitoring, and this design supports two deployment scenarios:
- It can be run directly on a clinician's or nurse's standard workstation in offline mode.
- It can be integrated as a service inside a larger clinical platform.

**Why the console runs PyTorch on a local workstation, and why it is more efficient to use ONNX on a server.** The console calls `normalize()` from `src/dataset.py` and `transformer_probs()` from `src/evaluate.py`, so it serves the evaluated model through the evaluated code: no export step and no second model file that could drift. Where torch is installed anyway, that is the simplest correct choice. The server integration has the opposite constraint, a container should start fast and never install torch, and will serve the same weights through ONNX Runtime.

Measured once on the shipped model while making this choice (torch 2.15, onnxruntime 1.32, 4 CPU threads):

| | PyTorch | ONNX Runtime |
|---|---:|---:|
| Predicted label on the 2,267 test windows | reference | identical on all |
| Largest difference in a class probability | reference | 8 × 10⁻⁷ |
| One window, median | 1.7 ms | 1.0 ms |
| Process start to first prediction | 1.5 s | 0.15 s |
| Peak memory of the process | 527 MB | 58 MB |

## Scalability & clinical production potential

While the WISDM 1.1 benchmark comprises 36 participants with roughly several tens of minutes of recorded activity per subject - a relatively modest data regime for Deep Learning architectures - the proposed transformer already outperforms the classical baseline across key evaluation metrics while maintaining a **~3 ms CPU inference latency**. In real-world clinical deployments collecting continuous telemetry across large patient cohorts, self-attention architectures are uniquely positioned to scale and capture subtle, cross-patient biomechanical patterns far more effectively than traditional models.

## Quick start

```bash
git clone https://github.com/denissimon/motion-phenotype.git
cd motion-phenotype

# Create and activate a virtual environment (for local workstation execution; skip inside containers)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt

python -m src.etl             # download (checksum-verified; archive/ as offline fallback) → clean.parquet
python -m src.etl --offline   # no network: restore the raw file from archive/ and verify
python -m src.features        # segmentation, sliding windows (NumPy views), subject split → windows.npz + meta
python -m src.export_windows  # windows.npz → Parquet (long + nested layouts) for browsing, each checked to rebuild X
python -m src.dataset         # smoke test: split tensors (TensorDatasets), class weights, normalization
python -m src.model           # smoke test: forward pass (both heads) + layer audit
python -m src.train           # retrain from scratch: baseline + transformer → models/model.pt (≈0.5 h, 4 CPU threads)
python -m src.evaluate        # sealed test split + time-shuffle ablation → models/evaluation_report.json
python -m app.main            # the console on http://127.0.0.1:8000
python -m pytest tests        # subject-disjoint splits, self-contained checkpoint, recorded metrics, console API

python -m experiments.exp_a_small      # run A - writes experiments/results/, never models/
python -m experiments.exp_b_magnitude  # run B
```

To inspect the generated Parquet datasets with SQL, see [docs/data_inspection.md](docs/data_inspection.md).

## Repository layout

```
src/config.py          Central configuration. Every pipeline stage imports from here
src/etl.py             Stage 1 - ETL: raw accelerometer text → validated, typed Parquet
src/features.py        Stage 2 - Feature engineering: clean Parquet → model-ready window tensors
src/export_windows.py  Stage 2 (optional) - Export: windows.npz → Parquet, for browsing the windows outside NumPy
src/dataset.py         Stage 3a - Dataset: Stage-2 window arrays → normalized torch tensors
src/model.py           Stage 3b - Model: encoder-only transformer with a stats-fusion head
src/metrics.py         Classification metrics, implemented from the confusion matrix → precision/recall/F1/log-loss
src/train.py           Stage 4 - Training: the HAR transformer + the logistic baseline
src/evaluate.py        Stage 5 - Evaluation: the shipped model on the sealed test split
tests/test_unseen.py   Stage 5 - the contract this repository claims, checked on unseen subjects
app/main.py            Stage 6 - Inference console: the model behind an HTTP API, and a page that reads it
app/static/            Stage 6 - the console related files, no build step
tests/test_console.py  Stage 6 - the console's API, checked against the evaluation it must agree with
experiments/           Runs A and B as scripts reusing src/train.py, plus results/*.json evidence
models/                model.pt (self-contained checkpoint) + training_report.json + evaluation_report.json
archive/               Offline copy of the raw dataset (gzip)
data/                  gitignored; where raw downloads, processed artifacts, and experiment checkpoints are saved
```

## Limitations and the path to clinical use

1. **Population shift.** Training data comes from healthy volunteers; a post-stroke or Parkinsonian gait looks different. The pipeline transfers, the weights do not. A clinical version must be trained and validated on the target population.
2. **Open-set reality.** The dataset is scripted (every second is one of six activities). Free-living data is often "none of the above", therefore a deployed model needs a rejection mechanism or an explicit *Other* class.
3. **Sensor placement.** Front-pocket phone ≠ wrist ≠ trunk sensor; each placement needs its own training data.
4. **Label granularity.** Medicine wants richer taxonomies (transfers, exercise repetitions, freezing-of-gait episodes): same architecture, new annotation.
5. **Regulation and privacy.** Output that informs diagnosis or treatment makes this software a medical device (FDA / EU MDR). Gait data is biometric; handle raw streams accordingly.

## v2 ideas

- subject-wise cross-validation (36-fold leave-one-subject-out) - the fix for the selection problem the test split exposed: a mean and an error bar per configuration instead of one number. Each participant acts as an unseen test fold once, producing 36 subject-level scores whose `mean ± std` gives a final evaluation independent of which 6 participants happened to land in a single test split. It will also show inter-subject performance variability across all participants
- temporal smoothing of the per-window predictions: eliminating isolated single-window errors inside continuous activities to prevent over-segmentation of activity episodes (e.g., counting 203 predicted bouts instead of 77 ground-truth bouts). Post-processing techniques include majority voting (sliding mode filter), EMA over softmax probabilities, and minimum bout duration (run-length) filtering
- DVC for data and model versioning
- an *Other* class (or calibrated *Unknown* confidence rejection via temperature scaling) - handling out-of-distribution movements in free-living data

## Reference and license

If you use this project or its code, please reference it as *motion-phenotype* (github.com/denissimon/motion-phenotype). 

License: MIT.

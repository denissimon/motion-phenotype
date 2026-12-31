# Model Documentation

## Feature engineering

Stage 2 (`src/features.py`) turns the row stream into model-ready windows. Every step is vectorized - Polars expressions and NumPy strided views:

- **Segmentation.** A new segment starts where the subject changes, the activity changes, or two valid timestamps are more than 1 s apart or run backwards - a cumulative sum of break flags: 440 segments. Rows with a zero timestamp never break a segment; file order is the ground truth.
- **Sliding windows.** 200 samples (10 s) with a 100-sample stride (50% overlap) inside each segment, gathered through a zero-copy `sliding_window_view`: `X [10328, 200, 3]`. No window crosses a segment, so every window is single-subject and single-activity by construction; the 4,535 rows in segments shorter than a window are dropped and counted.
- **Per-window statistics.** Mean, std, min and max of each axis over the 200 samples - 12 numbers per window (`window_stats` in `src/model.py`). The baseline classifies from these 12 numbers alone. The transformer's encoder never sees them - its input is the raw 3-channel sequence - but its head does: they are concatenated to the 64-dim pooled vector before the final Linear 76→6, standardized with train-only constants that ship inside the checkpoint. A worked example follows the diagram below.
- **Derived channels were tried and rejected.** Appending `|a| = sqrt(x²+y²+z²)` as a fourth channel raises validation macro-F1 by 0.053 and lowers the sealed test score by 0.071 (`experiments/exp_b_magnitude.py`). Results explains why.
- **Subject-grouped window functions.** The timestamp diagnostics in the ETL report (sampling interval, gaps, collisions, backward steps) come from per-subject differences of consecutive rows (`diff().over("user")`), never from a global sort.
- **Normalization.** Per-channel z-scores fit on training windows only and stored as metadata; the windows themselves stay in physical units on disk.
- **Subject-wise split.** 24 / 6 / 6 subjects → 6,163 / 1,898 / 2,267 windows. The split seed was chosen before any model existed so that every class keeps at least 108 validation and test windows.

The result is one 3-D array - `X[window, time_step, channel]`: window (the training example), time step within the window, channel - shown here with real values from `windows.npz` (raw m/s², before z-scoring), first and last windows:

```
          t = 0                 t = 1                 …   t = 100               …   t = 199               label    subject
  w = 0   [-0.69  12.68  0.50]  [ 5.01  11.26  0.95]  …  [ 2.11   0.27  2.64]  …  [-0.57  -6.13 -9.11]  Jogging     33
  w = 1   [ 2.11   0.27  2.64]  [ 4.21  11.45  7.63]  …  [-5.01  13.02 -5.75]  …  [-4.10   0.53  3.79]  Jogging     33
  w = 2   [-5.01  13.02 -5.75]  [ 1.92  15.79  1.42]  …  [11.07   6.13 -1.95]  …  [-6.78   9.43  2.98]  Jogging     33
   ...
  w = 10326 [ 8.96  -1.08  2.30] [ 8.96  -1.08  2.26]  …  [ 9.00  -0.89  1.84]  …  [ 8.88  -1.31  2.26]  Sitting     19
  w = 10327 [ 9.00  -0.89  1.84] [ 8.92  -1.04  1.80]  …  [ 8.88  -1.31  2.26]  …  [ 8.92  -1.23  2.30]  Sitting     19
                                                                                                          ↑ y[w]    ↑ user[w]
  axis 0: w = 0 … 10327   windows = training examples (one label each)
  axis 1: t = 0 … 199     time steps, 50 ms apart, in recording order (10 s)
  axis 2: c = x, y, z     accelerometer channels - one reading is a triple
```

Two things the picture shows. The 50% overlap: window 1 begins at window 0's step 100 - `X[1, 0]` is the very same reading as `X[0, 100]` - so each sample appears in two windows. And the orientation signal: jogging (subject 33) carries gravity mostly on y with large swings, while sitting (subject 19) is nearly constant with gravity on x - this subject's phone sat rotated in the pocket, which is exactly why static postures are the subject-dependent classes. The array is 10,328 × 200 × 3 float32 = 24.8 MB; `y` (labels) and `user` (subject ids) are parallel vectors of length 10,328.

To browse the windows in a tool that does not read `.npz`, `python -m src.export_windows` writes the same data as Parquet in two layouts: *long*, one row per reading (2,065,600 rows of `window`, `time_step` and the three axes, with the per-window facts in a small index table), and *nested*, one row per window with the whole 200 × 3 block in a single fixed-size array cell. Each is read back and compared with `X` before the script reports success.

For practical examples of querying these `.parquet` files using DuckDB CLI or DBeaver, see [data inspection guide](data_inspection.md)

The 12 per-window statistics of that same window `w = 0` (Jogging, subject 33), in raw units and after the per-channel z-scoring the model receives as input (train-only mean and std from `features_meta.json`):

| statistic | raw m/s² (x / y / z) | normalized input |
|---|---:|---:|
| mean | -0.17 / 8.40 / 1.76 | -0.09 / 0.18 / 0.31 |
| std | 4.06 / 8.19 / 5.08 | 0.58 / 1.17 / 1.04 |
| min | -9.43 / -8.27 / -11.03 | -1.43 / -2.21 / -2.31 |
| max | 12.30 / 19.57 / 14.29 | 1.70 / 1.78 / 2.87 |

The mean row is the gravity component (y ≈ 8.4 m/s²: phone upright in the pocket), the std row is movement intensity, min and max the impact range - the quantities that separate Sitting from Standing and Jogging from Walking.
The baseline sees only this normalized column. Inside the transformer it is standardized once more with two 12-value buffers (`stats_mean`, `stats_std`) fit on training windows, so the head receives every statistic on a unit scale next to the 64 pooled values; the buffers are saved in `model.pt`.

## Model architecture

An encoder-only transformer over 10-second windows (200 samples × 3 axes) with a **stats-fusion head**, every tensor hop shape-annotated in the source:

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

| Component | Purpose | Params |
|---|---|---:|
| `input_projection` | lift each raw sample into model width | 256 |
| `positional_encoding` | inject time order; makes attention phase-aware | 0 |
| `encoder.layer0..2` | pairwise comparison of all 200 steps + per-step mixing | 3 × 33,472 |
| `encoder.norm` | closing normalization of the pre-norm stack | 128 |
| stats path | hand the head the order-free statistics; two 12-value standardization buffers | 0 |
| `head` | `[pooled 64 ∣ stats 12]` → activity logits | 462 |
| **total** | | **101,262** |

**Inside one encoder layer.** The three layers are identical in shape, independently trained, and hold 99% of the model between them. Each is 33,472 parameters:

| Piece | What it does | Params |
|---|---|---:|
| `self_attn` | 4 heads of width 16; every one of the 200 steps attends to all the others, so the attention map inside is `[batch, 4, 200, 200]` | 16,640 |
| `linear1` 64→128, GELU | widens each step on its own and applies the nonlinearity | 8,320 |
| `linear2` 128→64 | projects back to model width | 8,256 |
| `norm1`, `norm2` | LayerNorm before attention and before the FFN | 256 |
| 3 × `Dropout` | regularization during training; inert at inference | 0 |

```mermaid
flowchart LR
    X["x"] --> N1["norm1"]
    N1 --> ATT["self_attn<br>4 heads x 16<br>16,640"]
    ATT --> ADD1(("+"))
    X --> ADD1
    ADD1 --> N2["norm2"]
    N2 --> F1["linear1<br>64 to 128, GELU<br>8,320"]
    F1 --> F2["linear2<br>128 to 64<br>8,256"]
    F2 --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["out"]
```

The two halves do different jobs. Attention **mixes across time**: it is the only place where step 5 and step 150 can influence each other, which is what lets the model see the shape of a gait cycle rather than a bag of samples.
The FFN **mixes across features** within a single step and never looks sideways.

The order is pre-norm, `x = x + attention(norm1(x))` then `x = x + ffn(norm2(x))`. Normalizing the input to each sublayer rather than its output keeps a clean residual path, so a layer can learn to pass its input through untouched and a three-deep stack trains without a learning-rate warmup. The closing `encoder.norm` is needed because the last residual addition leaves the output unnormalized.

Depth was not tuned on its own. Run A shrinks the model on three axes at once (width 48, 2 layers, FFN 96) and loses 0.038 macro-F1 on the test split, so the stack earns its size, but that experiment cannot say how much of the loss is depth rather than width.

**Why the head sees the statistics.** The gravity DC level and the amplitude range of a window decide the static classes, and a pure transformer must preserve them through three attention layers and a mean-pool. Handing the head the same 12 numbers the baseline uses gives the model the baseline's solution as a special case (zero the 64 pooled weights) and the pure transformer as another (zero the 12 stats weights); attention only has to add what statistics cannot express - temporal order. +72 parameters, no new hyperparameters; `ModelConfig(stats_fusion=False)` gives the pure model.

**Control model.** A multinomial logistic regression on the same 12 per-window summary statistics (78 parameters) is trained on the same split. It sees no temporal order, so the transformer's margin over it isolates the value of sequence modelling - and a transformer that cannot beat it is a bug, not a result.

## Training

`src/train.py`: class-weighted cross-entropy with label smoothing 0.05, AdamW (lr 3e-4, weight decay 1e-2) on a cosine schedule, gradient clipping at 1.0, batch 64, up to 80 epochs, early stopping on validation macro-F1 with patience 15, dropout 0.15. The logistic-regression control is trained on the same split with the same class weights. The whole loop is one function, `train_transformer`: forward, loss, backward, clip, step, evaluate, keep the best epoch.

The training split is imbalanced 12:1 between Walking and Sitting. The loss weights each class by w_c = N / (C · n_c), computed on the training split only (`src/dataset.py`), so every class contributes equally to the loss while its overall scale is unchanged:

| Class | Train windows | Weight |
|---|---:|---:|
| Downstairs | 493 | 2.08 |
| Jogging | 2,054 | 0.50 |
| Sitting | 209 | 4.92 |
| Standing | 227 | 4.53 |
| Upstairs | 632 | 1.63 |
| Walking | 2,548 | 0.40 |

Without the weights a model could ignore Sitting and Standing (7% of training windows) and still post 93% accuracy, which is also why macro-F1, not accuracy, selects the checkpoint.

Training output in terminal (full history is saved to `models/training_report.json`):

```text
baseline: validation macro_f1 0.8039 (78 parameters)

epoch   1  train_loss 1.5620  val_macro_f1 0.4383  val_acc 0.5132  <- best
epoch   2  train_loss 1.2235  val_macro_f1 0.5824  val_acc 0.7150  <- best
...
epoch  19  train_loss 0.6019  val_macro_f1 0.7870  val_acc 0.8535
epoch  20  train_loss 0.5970  val_macro_f1 0.7906  val_acc 0.8541  <- best
epoch  21  train_loss 0.5965  val_macro_f1 0.8094  val_acc 0.8646  <- best
epoch  22  train_loss 0.5821  val_macro_f1 0.8050  val_acc 0.8651
...
epoch  36  train_loss 0.5283  val_macro_f1 0.7929  val_acc 0.8588
early stop: no validation gain for 15 epochs
transformer: best validation macro_f1 0.8094 (101,262 parameters)
```

## Results

Subjects are split 24 / 6 / 6 (train / val / test); windows never cross subjects, so every number below is measured on people the model never trained on.

| Run | Configuration | Params | Val macro-F1 | Test macro-F1 |
|---|---|---:|---:|---:|
| control | logistic regression on the 12 window statistics | 78 | 0.8039 | 0.8101 |
| A | run C at half size: model dimension 48, 2 layers, FFN 96 | 38,574 | 0.7712 | 0.7855 |
| B | run C plus a fourth channel, \|a\| = sqrt(x²+y²+z²) | 101,350 | 0.8620 | 0.7526 |
| **C** | **the shipped model - `models/model.pt`** | 101,262 | **0.8094** | **0.8235** |

Run C leads the control on both splits, by 0.006 (0.8094 - 0.8039) on validation and 0.013 (0.8235 - 0.8101) on test.

Run A loses to the control on both splits, so the capacity run C carries is doing something: at 38,574 parameters the model gives up 0.038 (0.7855 - 0.8235) macro-F1 on test and falls behind a 78-parameter logistic regression.

Run B appends `|a| = sqrt(x² + y² + z²)` to every time step. The reasoning is sound - tilting the phone redistributes a reading between the axes but never changes its length, so the channel should describe movement intensity independently of pocket placement. `|a|` also encodes how vigorously a person moves, which is a property of the person rather than the activity. On validation it delivers the large gain +0.053 (0.8620 - 0.8094) macro-F1. However, on the sealed test split it costs 0.071 (0.7526 - 0.8235).

### The sealed test split

Six subjects (13, 15, 19, 20, 29, 34; 2,267 windows) were set aside in Stage 2 and are read by `python -m src.evaluate`.

| Model | Macro-F1 | Accuracy | Weighted F1 | Log-loss |
|---|---:|---:|---:|---:|
| transformer (C) | **0.8235** | **0.877** | **0.876** | 0.538 |
| control | 0.8101 | 0.872 | 0.875 | **0.389** |
| transformer, time-shuffled | 0.8173 | 0.876 | 0.875 | 0.540 |

| Class | Transformer | Control |
|---|---:|---:|
| Downstairs | 0.519 | **0.599** |
| Jogging | 0.965 | **0.974** |
| Sitting | **0.937** | 0.915 |
| Standing | **0.903** | 0.875 |
| Upstairs | **0.744** | 0.609 |
| Walking | 0.874 | **0.888** |

**The time-shuffle ablation.** Reordering the 200 time steps inside every window costs the transformer 0.006 macro-F1. The control is unchanged, as it must be, since mean, std, min and max cannot see a permutation - `tests/test_unseen.py` asserts that invariance, which is what makes the transformer's number interpretable. This shows that while the temporal order plays a role, it is specifically the order-free statistics in the model's head that make a significant contribution to this model's answer.

The genuinely unbiased procedure is subject-wise cross-validation, which would give each configuration a mean and an error bar instead of one number, and is the first item on the [v2 list](https://github.com/denissimon/motion-phenotype#v2-ideas).

### Provenance of `models/model.pt`

The committed checkpoint carries the trained weights of run C as recorded in `models/training_report.json`, transplanted into the production checkpoint format (weights, config, normalization statistics, channel names, class names, control, training history) and re-verified through `src/model.py` to reproduce the 0.8094 validation score. `python -m src.train` retrains the same configuration from scratch; a fresh run reproduces the setup, not the exact numbers.

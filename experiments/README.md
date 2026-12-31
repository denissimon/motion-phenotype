# Architecture experiments

Why the shipped model is built the way it is, in two runs. Each is a small file: a name plus a `ModelConfig`, 
trained by the production functions in `src/train.py` (same data, optimizer, schedule and metrics), so a run differs
from the shipped model in one thing only.

| Run | File | Configuration | Params | Val macro-F1 | Test macro-F1 |
|---|---|---|---:|---:|---:|
| control | (in `src/train.py`) | logistic regression on the 12 window statistics | 78 | 0.8039 | 0.8101 |
| A | `exp_a_small.py` | run C at half size: model dimension 48, 2 layers, FFN 96 | 38,574 | 0.7712 | 0.7855 |
| B | `exp_b_magnitude.py` | run C plus a fourth channel, \|a\| | 101,350 | 0.8620 | 0.7526 |
| **C** | **`python -m src.train`** | **the shipped model - `models/model.pt`** | 101,262 | **0.8094** | **0.8235** |

Run A falls behind the 78-parameter control on both splits, so the capacity in run C is earning its place rather than padding it.

Run B is the one worth reading. A physically well-motivated extra channel wins model selection by the largest margin in the project and then loses more than any other change on the sealed test subjects; the main README's Results section explains the mechanism.

`results/*.json` hold each run's validation evidence: per-class metrics, the confusion matrix and the per-epoch history. Run C's own report is `models/training_report.json` and its sealed-split numbers are `models/evaluation_report.json`.

The test column exists because the split was read during the investigation into run B, after selection. Experiments themselves never touch it: they train, they score validation, and they stop.

## Running

```bash
python -m src.train                     # run C, the shipped model
python -m experiments.exp_a_small       # run A
python -m experiments.exp_b_magnitude   # run B
```

Experiments write `experiments/results/<name>.json` and a checkpoint under the gitignored `data/experiments/<name>/`; they never touch `models/`. Re-running reproduces the configuration, not the exact numbers (see the main README's note on run-to-run variance).

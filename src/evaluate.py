"""Stage 5 - Evaluation: the shipped model on the sealed test split.

The six test subjects were set aside when the split was drawn in Stage 2, and training never reads them. 
They are not a pristine estimate, though: the split was read while diagnosing an earlier model, 
and the shipped configuration was preferred partly because of what that showed. 
The README's Results section says how much that matters.

Three measurements, all on the test split:
  1. the transformer           - the shipped model
  2. the logistic control      - the same 12 window stats, no time order
  3. the time-shuffle ablation - every window's 200 time steps randomly reordered. 
     Summary stats are invariant to that permutation, so the control cannot notice; 
     whatever the transformer loses is what it was reading out of temporal order.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn

from src.config import (
    ACTIVITIES, 
    CHECKPOINT_PATH, 
    MODELS_DIR
)

from src.dataset import load_data
from src.metrics import summarize
from src.model import HARTransformer, ModelConfig, window_stats

EVALUATION_PATH = MODELS_DIR / "evaluation_report.json"
SHUFFLE_SEED = 11
BATCH_SIZE = 256


def load_checkpoint(path=CHECKPOINT_PATH) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["activities"] == list(ACTIVITIES), "class order drifted"
    return checkpoint


def build_model(checkpoint: dict) -> HARTransformer:
    model = HARTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


@torch.no_grad()
def transformer_probs(
    model: HARTransformer, windows: torch.Tensor
) -> np.ndarray:
    """windows - Shape: [windows, 200, channels]. Returns - Shape: [windows, 6]."""
    batches = [
        torch.softmax(model(windows[start : start + BATCH_SIZE]), dim=1)
        for start in range(0, len(windows), BATCH_SIZE)
    ]
    return torch.cat(batches).numpy()                    # Shape: [windows, 6]


@torch.no_grad()
def control_probs(checkpoint: dict, windows: torch.Tensor) -> np.ndarray:
    """The logistic control, rebuilt from the checkpoint. Shape: [windows, 6]."""
    baseline = checkpoint["baseline"]
    linear = nn.Linear(len(baseline["feature_names"]), len(ACTIVITIES))
    linear.load_state_dict(baseline["state_dict"])
    mean = torch.tensor(baseline["feature_mean"])                   # Shape: [12]
    std = torch.tensor(baseline["feature_std"])                     # Shape: [12]
    features = (
        window_stats(windows) - mean
    ) / std                               # Shape: [windows, 12]
    return torch.softmax(linear(features), dim=1).numpy()  # Shape: [windows, 6]


def shuffle_time(windows: torch.Tensor, seed: int = SHUFFLE_SEED) -> torch.Tensor:
    """Reorder each window's time steps independently. Shape preserved.

    Per-window stats are unchanged by this (a permutation cannot move a mean, std, min or max), 
    so only a model that reads order can care.
    """
    generator = torch.Generator().manual_seed(seed)
    order = torch.argsort(
        torch.rand(windows.shape[:2], generator=generator), dim=1
    )                                                    # Shape: [windows, 200]
    return torch.gather(windows, 1, order.unsqueeze(-1).expand_as(windows))


def main() -> None:
    checkpoint = load_checkpoint()
    data = load_data()
    windows, labels = data.datasets["test"].tensors      # [2267, 200, 3], [2267]
    labels = labels.numpy()
    model = build_model(checkpoint)
    shuffled_windows = shuffle_time(windows)             # Shape: [2267, 200, 3]

    def score(probabilities: np.ndarray) -> dict:
        return summarize(labels, probabilities.argmax(axis=1), probabilities)

    results = {
        "transformer": score(transformer_probs(model, windows)),
        "control": score(control_probs(checkpoint, windows)),
        "transformer_time_shuffled": score(transformer_probs(model, shuffled_windows)),
        "control_time_shuffled": score(control_probs(checkpoint, shuffled_windows))
    }

    report = {
        "split": "test",
        "subjects": data.metadata["split_users"]["test"],
        "windows": int(len(labels)),
        "class_counts": data.metadata["class_counts"]["test"],
        "channels": checkpoint["channels"],
        "shuffle_seed": SHUFFLE_SEED,
        "results": results,
        "val_metrics_for_reference": checkpoint["val_metrics"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")
    }
    EVALUATION_PATH.write_text(json.dumps(report, indent=2) + "\n")

    transformer, control = results["transformer"], results["control"]
    shuffled = results["transformer_time_shuffled"]
    print(
        f"[evaluate] test split: {len(labels):,} windows, "
        f"subjects {report['subjects']}\n"
    )
    header = f"{'model':<28}{'macro-F1':>10}{'accuracy':>10}"
    print(f"{header}{'weighted-F1':>13}{'log-loss':>10}")
    for name, metrics in (
        ("transformer", transformer),
        ("control", control),
        ("transformer, time-shuffled", shuffled)
    ):
        print(
            f"{name:<28}{metrics['macro_f1']:>10.4f}{metrics['accuracy']:>10.4f}"
            f"{metrics['weighted_f1']:>13.4f}{metrics['log_loss']:>10.4f}"
        )
    print(
        f"\n  transformer - control      "
        f"{transformer['macro_f1'] - control['macro_f1']:+.4f}"
    )
    print(
        f"  cost of shuffling time     "
        f"{shuffled['macro_f1'] - transformer['macro_f1']:+.4f}"
    )
    print(
        f"  control, shuffled          "
        f"{results['control_time_shuffled']['macro_f1']:.4f}"
        f"  (identical by construction)"
    )
    print(f"\n{'class':<12}{'transformer':>12}{'control':>10}{'support':>9}")
    for activity in ACTIVITIES:
        print(
            f"{activity:<12}{transformer['per_class'][activity]['f1']:>12.3f}"
            f"{control['per_class'][activity]['f1']:>10.3f}"
            f"{transformer['per_class'][activity]['support']:>9}"
        )
    print(f"\n[evaluate] OK - wrote {EVALUATION_PATH}")


if __name__ == "__main__":
    main()

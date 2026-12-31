"""Experiment B - a fourth input channel: |a| = sqrt(x² + y² + z²).

The vector length is unchanged by phone orientation, so it looks like the ideal extra feature: 
movement intensity without reference to how the phone sits in the pocket. 
On validation it delivers, +0.053 macro-F1. On the sealed test split it costs 0.071.

The reason is that |a| also encodes how *vigorously* a person moves, which is a property of the person. 
Across the 36 subjects the std of |a| while walking runs from 3.1 to 5.5 m/s², and the test subjects
average 4.94 vs the training subjects' 4.45. A model given that channel can fit the training subjects' vigor, 
and pays for it on new people. The logistic control says the same thing more cheaply: it too scores lower with
16 stats than with 12.

Kept in the repository because it is the most useful negative result here - a feature that is physically 
well motivated, wins model selection, and still does not transfer.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import TensorDataset

from experiments.common import run_experiment
from src.config import WINDOWS_NPZ_PATH
from src.dataset import (
    SPLITS,
    HARData,
    class_weights_from,
    load_metadata,
    normalize
)
from src.model import ModelConfig
from src.train import TrainConfig

CHANNELS_4 = ("acceleration_x", "acceleration_y", "acceleration_z", "magnitude")


def load_data_with_magnitude() -> HARData:
    """Stage-2 windows plus the magnitude channel, normalized on train only."""
    metadata = load_metadata()
    arrays = np.load(WINDOWS_NPZ_PATH)
    windows = arrays["X"]                          # Shape: [windows, 200, 3] m/s²
    labels, subject = arrays["y"], arrays["user"]
    magnitude = np.linalg.norm(windows, axis=2, keepdims=True)   # [windows, 200, 1]
    windows = np.concat([windows, magnitude], axis=2).astype(np.float32)

    masks = {
        split: np.isin(subject, metadata["split_users"][split])
        for split in SPLITS
    }
    train_windows = windows[masks["train"]]        # Shape: [train_windows, 200, 4]
    metadata = {
        **metadata,
        "channels": list(CHANNELS_4),
        "norm_mean": train_windows.mean(axis=(0, 1), dtype=np.float64)
        .round(6)
        .tolist(),                                 # Shape: [4]
        "norm_std": train_windows.std(axis=(0, 1), dtype=np.float64)
        .round(6)
        .tolist()                                 # Shape: [4]
    }
    windows = normalize(windows, metadata)         # Shape: [windows, 200, 4]
    datasets = {
        split: TensorDataset(
            torch.from_numpy(windows[mask]), torch.from_numpy(labels[mask])
        )
        for split, mask in masks.items()
    }
    return HARData(
        datasets, class_weights_from(labels[masks["train"]]), metadata
    )


if __name__ == "__main__":
    run_experiment(
        "exp_b_magnitude",
        ModelConfig(
            input_features=len(CHANNELS_4), dropout=TrainConfig().dropout
        ),
        loader=load_data_with_magnitude
    )

"""Stage 3a - Dataset: Stage-2 window arrays → normalized torch tensors.

Responsibilities kept deliberately narrow:
  * load windows.npz + features_meta.json and re-assert their contract
  * apply the frozen normalization for the TRAIN split (the fit happened in Stage 2;
    this module only ever transforms - the same math the FastAPI server uses)
  * hand each split to PyTorch as a TensorDataset
  * derive class weights from the TRAIN split for the loss function

load_data() is used in Stage 4 (train.py), Stage 5 (evaluate.py), experiments/common.py, tests/test_unseen.py
"""
from __future__ import annotations

import json
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.config import (
    ACTIVITIES,
    CHANNEL_COUNT,
    CLASS_COUNT,
    FEATURES_METADATA_PATH,
    WINDOW_SIZE,
    WINDOWS_NPZ_PATH
)

SPLITS = ("train", "val", "test")


class HARData(NamedTuple):
    datasets: dict[str, TensorDataset]   # split name -> (windows, labels) tensors
    class_weights: torch.Tensor          # Shape: [6] - for CrossEntropyLoss
    metadata: dict                       # features_meta.json content


def load_metadata() -> dict:
    metadata = json.loads(FEATURES_METADATA_PATH.read_text())
    # The class-id contract must be identical across every stage.
    assert metadata["activities"] == list(ACTIVITIES), "class order drifted"
    assert metadata["window_size"] == WINDOW_SIZE, "window size drifted"
    return metadata


def normalize(windows: np.ndarray, metadata: dict) -> np.ndarray:
    """(windows - train_mean) / train_std, per channel. Training AND serving.

    windows - Shape: [..., 200, channels] float32; constants broadcast over the last axis.
    """
    mean = np.asarray(metadata["norm_mean"], dtype=np.float32)   # Shape: [3]
    std = np.asarray(metadata["norm_std"], dtype=np.float32)     # Shape: [3]
    return (windows - mean) / std                                # Shape: unchanged


def class_weights_from(train_labels: np.ndarray) -> torch.Tensor:
    """Balanced weights: weight = total / (classes * class_count).

    Walking lands near 0.40, Sitting near 4.92.
    """
    counts = np.bincount(train_labels, minlength=CLASS_COUNT)          # Shape: [6]
    assert (counts > 0).all(), f"empty class in the train split: {counts}"
    weights = len(train_labels) / (CLASS_COUNT * counts)               # Shape: [6]
    return torch.as_tensor(weights, dtype=torch.float32)


def load_data() -> HARData:
    metadata = load_metadata()
    arrays = np.load(WINDOWS_NPZ_PATH)
    
    X, y, user = arrays["X"], arrays["y"], arrays["user"]
    assert X.shape[1:] == (WINDOW_SIZE, CHANNEL_COUNT)
    assert X.dtype == np.float32
    assert y.shape == user.shape == (X.shape[0],)

    X = normalize(X, metadata)                      # Shape: [windows, 200, 3]

    subjects_per_split = {
        split: np.asarray(metadata["split_users"][split])
        for split in SPLITS
    }
    
    datasets: dict[str, TensorDataset] = {}
    
    for split in SPLITS:
        mask = np.isin(user, subjects_per_split[split])      # Shape: [windows]
        datasets[split] = TensorDataset(
            torch.from_numpy(X[mask]),              # Shape: [split_windows, 200, 3]
            torch.from_numpy(y[mask]),              # Shape: [split_windows]
        )
        assert len(datasets[split]) == metadata["window_counts"][split], (
            f"{split}: window count drifted against features_meta.json"
        )

    train_labels = datasets["train"].tensors[1].numpy()
    
    return HARData(datasets, class_weights_from(train_labels), metadata)


if __name__ == "__main__":
    data = load_data()

    for split in SPLITS:
        split_windows, split_labels = data.datasets[split].tensors
        print(
            f"{split:<5} windows {tuple(split_windows.shape)} "
            f"{split_windows.dtype} | labels {tuple(split_labels.shape)} "
            f"{split_labels.dtype}"
        )
    
    print("class weights:", {
        activity: round(weight, 3)
        for activity, weight in zip(ACTIVITIES, data.class_weights.tolist())
    })
    
    train_windows, _ = data.datasets["train"].tensors
    print(
        f"train windows after normalization: mean ≈ {train_windows.mean(dim=(0, 1))}, "
        f"std ≈ {train_windows.std(dim=(0, 1))}"
    )

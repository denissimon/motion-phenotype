"""Stage 5 - the contract this repository claims, checked on unseen subjects.

Every assertion here is a property the project must not silently lose: the split really is subject-disjoint, 
the checkpoint really is self-contained, inference really is deterministic, the normalization constants really came
from training subjects only, and the shipped model really does what models/evaluation_report.json says it does 
on the six sealed test subjects.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.config import ACTIVITIES, CHANNEL_COUNT, WINDOW_SIZE, WINDOWS_NPZ_PATH
from src.dataset import load_data
from src.evaluate import (
    EVALUATION_PATH,
    build_model,
    control_probs,
    load_checkpoint,
    shuffle_time,
    transformer_probs
)
from src.metrics import summarize


@pytest.fixture(scope="module")
def bundle():
    """Checkpoint, data and both models' test-split predictions - computed once."""
    checkpoint = load_checkpoint()
    data = load_data()
    windows, labels = data.datasets["test"].tensors     # [2267, 200, 3], [2267]
    model = build_model(checkpoint)
    transformer_scores = transformer_probs(model, windows)  # [2267, 6]
    control_scores = control_probs(checkpoint, windows)     # [2267, 6]
    labels = labels.numpy()
    return {
        "checkpoint": checkpoint,
        "data": data,
        "model": model,
        "windows": windows,
        "labels": labels,
        "transformer": summarize(
            labels, transformer_scores.argmax(axis=1), transformer_scores
        ),
        "control": summarize(
            labels, control_scores.argmax(axis=1), control_scores
        ),
        "control_probs": control_scores
    }


def test_splits_are_subject_disjoint(bundle):
    """No person may appear in two splits: the whole premise of the metrics."""
    splits = bundle["data"].metadata["split_users"]
    train_subjects = set(splits["train"])
    validation_subjects = set(splits["val"])
    test_subjects = set(splits["test"])
    assert not train_subjects & validation_subjects
    assert not train_subjects & test_subjects
    assert not validation_subjects & test_subjects
    assert len(train_subjects | validation_subjects | test_subjects) == 36


def test_test_windows_belong_only_to_test_subjects(bundle):
    """The mask that built the split must not have leaked a window."""
    arrays = np.load(WINDOWS_NPZ_PATH)
    test_subjects = set(bundle["data"].metadata["split_users"]["test"])
    belongs_to_test = np.isin(arrays["user"], list(test_subjects))
    assert belongs_to_test.sum() == len(bundle["labels"])
    assert set(np.unique(arrays["user"][belongs_to_test])) == test_subjects


def test_checkpoint_is_self_contained(bundle):
    """Everything inference needs must travel inside models/model.pt."""
    checkpoint = bundle["checkpoint"]
    for required_key in (
        "model_state_dict", "model_config", "channels", "activities",
        "norm_mean", "norm_std", "split_users", "baseline"
    ):
        assert required_key in checkpoint, f"checkpoint is missing {required_key}"
    assert checkpoint["activities"] == list(ACTIVITIES)
    assert len(checkpoint["channels"]) == CHANNEL_COUNT
    assert len(checkpoint["norm_mean"]) == CHANNEL_COUNT
    assert len(checkpoint["norm_std"]) == CHANNEL_COUNT


def test_normalization_constants_are_fit_on_train_only(bundle):
    """Recompute from the training windows; validation and test must not move them."""
    metadata = bundle["data"].metadata
    arrays = np.load(WINDOWS_NPZ_PATH)
    train_windows = arrays["X"][
        np.isin(arrays["user"], metadata["split_users"]["train"])
    ]
    assert np.allclose(
        train_windows.mean(axis=(0, 1), dtype=np.float64),
        metadata["norm_mean"],
        atol=1e-5
    )
    assert np.allclose(
        train_windows.std(axis=(0, 1), dtype=np.float64),
        metadata["norm_std"],
        atol=1e-5
    )


def test_inference_is_deterministic(bundle):
    """Two passes over the same windows must give identical logits."""
    model = bundle["model"]
    windows = bundle["windows"][:64]                 # Shape: [64, 200, 3]
    with torch.no_grad():
        assert torch.equal(model(windows), model(windows))


def test_shapes_are_what_every_stage_promises(bundle):
    windows = bundle["windows"]
    assert windows.shape[1:] == (WINDOW_SIZE, CHANNEL_COUNT)
    with torch.no_grad():
        logits = bundle["model"](windows[:8])        # Shape: [8, 6]
    assert logits.shape == (8, len(ACTIVITIES))


def test_control_cannot_notice_a_time_shuffle(bundle):
    """Its 12 stats are permutation-invariant - so the ablation is valid.

    This is what makes the transformer's own shuffle result interpretable:
    any change there is about order, not about the perturbation itself.
    """
    shuffled = shuffle_time(bundle["windows"])       # Shape: [2267, 200, 3]
    assert not torch.equal(shuffled, bundle["windows"]), "the shuffle must change the input"
    probabilities = control_probs(bundle["checkpoint"], shuffled)
    assert np.allclose(probabilities, bundle["control_probs"], atol=1e-5)


def test_both_models_are_far_better_than_guessing(bundle):
    """A majority-class predictor is the floor neither model may sink to."""
    counts = np.bincount(bundle["labels"], minlength=len(ACTIVITIES))
    majority_accuracy = counts.max() / counts.sum()          # ≈ 0.35
    for model_name in ("transformer", "control"):
        assert bundle[model_name]["accuracy"] > majority_accuracy + 0.30
        assert bundle[model_name]["macro_f1"] > 0.60


def test_transformer_leads_the_control_on_the_unseen_subjects(bundle):
    """The claim the project makes, checked where it is spent: the test split."""
    assert bundle["transformer"]["macro_f1"] > bundle["control"]["macro_f1"]
    assert bundle["transformer"]["accuracy"] > bundle["control"]["accuracy"]


def test_transformer_separates_upstairs_better_than_the_control(bundle):
    """Where sequence shape clearly pays: climbing stairs, +0.13 F1."""
    transformer_classes = bundle["transformer"]["per_class"]
    control_classes = bundle["control"]["per_class"]
    assert (
        transformer_classes["Upstairs"]["f1"]
        > control_classes["Upstairs"]["f1"] + 0.10
    )


def test_evaluation_report_matches_a_fresh_run(bundle):
    """models/evaluation_report.json must not drift from the shipped weights."""
    report = json.loads(EVALUATION_PATH.read_text())
    assert report["split"] == "test"
    assert report["subjects"] == bundle["data"].metadata["split_users"]["test"]
    for model_name in ("transformer", "control"):
        recorded = report["results"][model_name]
        for metric in ("macro_f1", "accuracy", "weighted_f1"):
            assert recorded[metric] == pytest.approx(
                bundle[model_name][metric], abs=1e-4
            )

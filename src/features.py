"""Stage 2 - Feature engineering: clean Parquet → model-ready window tensors.

Turns the row stream into fixed-length, single-activity windows:
  1. Segmentation - a new segment starts whenever the subject changes, the activity changes, or two valid timestamps 
  are more than GAP_NS apart (or run backwards). Rows with a zero timestamp never break a segment: file order is the 
  ground truth for sample order.
  2. Windowing - WINDOW_SIZE samples with WINDOW_STRIDE step inside each segment, via a zero-copy NumPy sliding-window 
  view. No window ever crosses a segment boundary, so every window is single-subject and single-activity by construction.
  3. Subject-wise split - 24/6/6 subjects for train/validation/test (seeded permutation). 
  Test subjects are people the model has never seen; window overlap cannot leak across splits.
  4. Normalization stats - per-channel mean and std computed from TRAIN windows only, stored as metadata; the windows
  themselves stay in physical units.

Outputs:
  data/processed/windows.npz         X, y, user, start_row_id
  data/processed/features_meta.json  parameters, split, stats, distributions
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from src.config import (
    ACTIVITIES,
    CHANNELS,
    CHANNEL_COUNT,
    CLASS_COUNT,
    CLEAN_PARQUET_PATH,
    FEATURES_METADATA_PATH,
    GAP_NS,
    SENSOR_AXES,
    SPLIT_SEED,
    USER_SPLIT_COUNTS,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    WINDOWS_NPZ_PATH
)
from src.etl import CLEAN_SCHEMA


def load_clean() -> pl.DataFrame:
    """Load Stage-1 output and re-assert its contract at the stage boundary."""
    frame = pl.read_parquet(CLEAN_PARQUET_PATH)
    assert dict(frame.schema) == CLEAN_SCHEMA, (
        f"stage-1 contract broken: {dict(frame.schema)}"
    )
    return frame.sort("row_id")  # Parquet preserves order; make it explicit anyway


def add_segments(frame: pl.DataFrame) -> pl.DataFrame:
    """Assign a segment_id to every row (vectorized break-flag cumulative sum)."""
    timestamp_delta = pl.col("timestamp_ns") - pl.col("timestamp_ns").shift(1)
    
    both_timestamps_valid = (pl.col("timestamp_ns") > 0) & (pl.col("timestamp_ns").shift(1) > 0)
    
    starts_new_segment = (
        (pl.col("user") != pl.col("user").shift(1))
        | (pl.col("activity") != pl.col("activity").shift(1))
        | (
            both_timestamps_valid
            & ((timestamp_delta > GAP_NS) | (timestamp_delta < 0))
        )
    ).fill_null(True)  # the first row of the file starts the first segment
    
    return frame.with_columns(segment_id=starts_new_segment.cum_sum())


def extract_windows(
    frame: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Segmented rows → (X, y, user, start_row_id, stats).

    Fully vectorized: window starts are selected with Polars expressions,
    samples are gathered through a zero-copy sliding-window view.
    """
    positioned = frame.with_row_index("row_index").with_columns(
        position_in_segment=pl.int_range(pl.len(), dtype=pl.UInt32).over("segment_id"),
        segment_length=pl.len().over("segment_id")
    )
    window_starts = positioned.filter(
        (pl.col("position_in_segment") % WINDOW_STRIDE == 0)
        & (pl.col("position_in_segment") + WINDOW_SIZE <= pl.col("segment_length"))
    ).select(
        "row_index", "row_id", "user", label=pl.col("activity").to_physical()
    )

    signal = frame.select(*SENSOR_AXES).to_numpy()       # Shape: [rows, 3] float32
    row_activities = frame["activity"].to_physical().to_numpy()   # Shape: [rows]
    row_subjects = frame["user"].to_numpy()                       # Shape: [rows]

    start_indices = window_starts["row_index"].to_numpy()         # Shape: [windows]
    
    # View over every possible window position - no data is copied here.
    strided_view = sliding_window_view(
        signal, WINDOW_SIZE, axis=0
    )                                     # Shape: [rows-199, 3, 200] (a view)
    
    X = np.ascontiguousarray(
        strided_view[start_indices].swapaxes(1, 2)   # [windows, 3, 200] -> [windows, 200, 3]
    ).astype(np.float32)
    assert X.shape[2] == CHANNEL_COUNT, (
        f"{X.shape[2]} channels, expected {CHANNEL_COUNT}"
    )
    
    y = window_starts["label"].to_numpy().astype(np.int64)        # Shape: [windows]
    user = window_starts["user"].to_numpy().astype(np.int32)      # Shape: [windows]
    start_row_id = window_starts["row_id"].to_numpy()             # Shape: [windows]

    # Smoke check against indexing bugs: a window's last sample must carry the
    # same activity and subject as its first (guaranteed by segmentation).
    end_indices = start_indices + WINDOW_SIZE - 1
    assert (
        row_activities[start_indices] == row_activities[end_indices]
    ).all(), "window crosses activity"
    assert (
        row_subjects[start_indices] == row_subjects[end_indices]
    ).all(), "window crosses subject"

    stats = {
        "segments": (
            int(frame["segment_id"].n_unique())
            if "segment_id" in frame.columns
            else None
        ),
        "rows_total": frame.height,
        "rows_in_short_segments": positioned.filter(
            pl.col("segment_length") < WINDOW_SIZE
        ).height,
        "windows": int(X.shape[0])
    }
    
    return X, y, user, start_row_id, stats


def split_users(seed: int) -> dict[str, np.ndarray]:
    """Seeded disjoint subject split; subjects, not rows, are the split unit."""
    train_count, validation_count, test_count = USER_SPLIT_COUNTS
    shuffled = np.random.default_rng(seed).permutation(np.arange(1, 37))

    # The three counts must cover everyone.
    assert train_count + validation_count + test_count == len(shuffled), (
        f"USER_SPLIT_COUNTS {USER_SPLIT_COUNTS} must add up to {len(shuffled)} subjects"
    )

    return {
        "train": np.sort(shuffled[:train_count]),
        "val": np.sort(shuffled[train_count : train_count + validation_count]),
        "test": np.sort(shuffled[train_count + validation_count :])
    }


def class_counts(labels: np.ndarray) -> dict[str, int]:
    counts = np.bincount(labels, minlength=CLASS_COUNT)      # Shape: [6]
    return {
        activity: int(count) for activity, count in zip(ACTIVITIES, counts)
    }


def main() -> None:
    start_time = time.perf_counter()
    frame = add_segments(load_clean())
    X, y, user, start_row_id, stats = extract_windows(frame)
    stats["segments"] = int(frame["segment_id"].max())

    splits = split_users(SPLIT_SEED)
    every_split_subject = np.concat(list(splits.values()))
    assert len(np.unique(every_split_subject)) == 36, (
        "the split must partition all 36 subjects"
    )

    masks = {
        split: np.isin(user, split_subjects)
        for split, split_subjects in splits.items()
    }
    assert sum(mask.sum() for mask in masks.values()) == len(y), (
        "masks must partition the windows"
    )
    for split, mask in masks.items():
        covered_classes = np.unique(y[mask])
        assert len(covered_classes) == CLASS_COUNT, (
            f"{split} split covers only {len(covered_classes)}/{CLASS_COUNT} "
            f"classes with seed {SPLIT_SEED} - choose another seed"
        )

    # Normalization is fit on train windows only; 
    # validation and test are only ever transformed with these frozen values (also at inference time).
    train_X = X[masks["train"]]                      # Shape: [train_windows, 200, 3]
    channel_mean = train_X.mean(axis=(0, 1), dtype=np.float64)         # Shape: [3]
    channel_std = train_X.std(
        axis=(0, 1), dtype=np.float64
    )                                                                  # Shape: [3]
    assert (channel_std > 1e-3).all(), (
        f"near-zero channel std: {channel_std}"
    )

    WINDOWS_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        WINDOWS_NPZ_PATH, X=X, y=y, user=user, start_row_id=start_row_id
    )

    metadata = {
        "window_size": WINDOW_SIZE,
        "window_stride": WINDOW_STRIDE,
        "gap_ns": GAP_NS,
        "split_seed": SPLIT_SEED,
        "activities": list(ACTIVITIES),
        "channels": list(CHANNELS),
        "split_users": {
            split: subjects.tolist() for split, subjects in splits.items()
        },
        "window_counts": {
            split: int(mask.sum()) for split, mask in masks.items()
        },
        "class_counts": {
            split: class_counts(y[mask])
            for split, mask in masks.items()
        },
        "norm_mean": channel_mean.round(6).tolist(),
        "norm_std": channel_std.round(6).tolist(),
        **stats,
        "X_shape": list(X.shape),
        "npz_bytes": WINDOWS_NPZ_PATH.stat().st_size,
        "elapsed_s": round(time.perf_counter() - start_time, 2),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    FEATURES_METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    print("[features] report")
    for name in (
        "segments", "rows_total", "rows_in_short_segments", "windows",
        "X_shape", "npz_bytes", "norm_mean", "norm_std", "elapsed_s"
    ):
        print(f"  {name:<24} {metadata[name]}")
    for split in ("train", "val", "test"):
        subjects_in_split = metadata["split_users"][split]
        total = metadata["window_counts"][split]
        print(f"  {split}: {total:,} windows, subjects {subjects_in_split}")
        distribution = metadata["class_counts"][split]
        print(
            "    "
            + "  ".join(
                f"{activity}={count}" for activity, count in distribution.items()
            )
        )
    print(
        f"\n[features] OK - wrote {WINDOWS_NPZ_PATH} and {FEATURES_METADATA_PATH}"
    )


if __name__ == "__main__":
    main()

""" Stage 2 (optional) - Export: windows.npz → Parquet, for browsing the windows outside NumPy.

windows.npz is a zip of four arrays. Three are per-window vectors (y, user, start_row_id); 
the fourth, X, is three-dimensional:

    X[window, time_step, channel]                    # Shape: [10328, 200, 3]

A table has two dimensions, so X is written in two layouts. Both are lossless: each is read back and 
compared with the original before this script reports success.

  * Long - one row per accelerometer reading. `reshape` folds the window and time-step axes into rows, 
    and two index columns record where each row came from. The per-window facts go to their own small table, 
    joined on `window`, so they are not repeated 200 times. Contains 2,065,600 rows (10,328 windows x 200 steps).

        windows_long.parquet    window, time_step, acceleration_x/y/z
        windows_index.parquet   window, user, label, activity, start_row_id

  * Nested - one row per window, with the whole [200, 3] block in a single cell of Polars' fixed-size Array type, 
    which Parquet stores natively. Contains 10,328 rows.

        windows_nested.parquet  window, user, label, activity, start_row_id, X
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.config import (
    ACTIVITIES, 
    CHANNELS, 
    PROCESSED_DIR, 
    WINDOWS_NPZ_PATH
)

WINDOWS_LONG_PARQUET_PATH = PROCESSED_DIR / "windows_long.parquet"
WINDOWS_INDEX_PARQUET_PATH = PROCESSED_DIR / "windows_index.parquet"
WINDOWS_NESTED_PARQUET_PATH = PROCESSED_DIR / "windows_nested.parquet"


def index_table(y: np.ndarray, user: np.ndarray, start_row_id: np.ndarray) -> pl.DataFrame:
    """One row per window: who moved, what they did, where the window starts."""
    return pl.DataFrame({
        "window": np.arange(len(y), dtype=np.uint32),          # Shape: [windows]
        "user": user,
        "label": y,
        "activity": pl.Series(np.asarray(ACTIVITIES)[y], dtype=pl.Enum(ACTIVITIES)),
        "start_row_id": start_row_id,                          # row in clean.parquet
    })


def long_table(X: np.ndarray) -> pl.DataFrame:
    """One row per reading: [windows, 200, 3] → [windows · 200, 3]."""
    window_count, window_size, channel_count = X.shape
    readings = X.reshape(window_count * window_size, channel_count)   # Shape: [2065600, 3] (a view)
    return pl.DataFrame({
        # 0,0,…,0, 1,1,…,1, …  - each window id repeated once per time step
        "window": np.repeat(np.arange(window_count, dtype=np.uint32), window_size),
        # 0,1,…,199, 0,1,…,199, …  - the time steps, once per window
        "time_step": np.tile(np.arange(window_size, dtype=np.uint16), window_count),
        **{name: readings[:, channel] for channel, name in enumerate(CHANNELS)}
    })


def nested_table(X: np.ndarray, index: pl.DataFrame) -> pl.DataFrame:
    """One row per window; the [200, 3] block sits in one Array cell."""
    block = pl.Array(pl.Float32, X.shape[1:])                  # Array(Float32, shape=(200, 3))
    return index.with_columns(X=pl.Series(X, dtype=block))


def main() -> None:
    arrays = np.load(WINDOWS_NPZ_PATH)
    X, y, user = arrays["X"], arrays["y"], arrays["user"]      # Shape: [10328, 200, 3], [10328], [10328]
    assert X.shape[2] == len(CHANNELS), f"{X.shape[2]} channels, expected {len(CHANNELS)}"

    index = index_table(y, user, arrays["start_row_id"])
    tables = {
        WINDOWS_LONG_PARQUET_PATH: long_table(X),
        WINDOWS_INDEX_PARQUET_PATH: index,
        WINDOWS_NESTED_PARQUET_PATH: nested_table(X, index)
    }
    for path, table in tables.items():
        table.write_parquet(path, compression="zstd", statistics=True)

    # Lossless: rebuild the 3-D array from each layout and compare.
    from_long = (
        pl.read_parquet(WINDOWS_LONG_PARQUET_PATH)
        .sort("window", "time_step")
        .select(CHANNELS)
        .to_numpy()
        .reshape(X.shape)                                      # Shape: [10328, 200, 3]
    )
    from_nested = pl.read_parquet(WINDOWS_NESTED_PARQUET_PATH)["X"].to_numpy()
    assert np.array_equal(from_long, X), "long layout does not rebuild X"
    assert np.array_equal(from_nested, X), "nested layout does not rebuild X"

    print(f"[export] {WINDOWS_NPZ_PATH.name}: X {X.shape} {X.dtype}, "
          f"{WINDOWS_NPZ_PATH.stat().st_size / 1e6:.1f} MB")
    for path, table in tables.items():
        print(f"  {path.name:<24} {table.height:>9,} rows x {table.width} columns  "
              f"{path.stat().st_size / 1e6:>5.1f} MB")
    print(f"\n[export] OK - both layouts rebuild X exactly; wrote to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()

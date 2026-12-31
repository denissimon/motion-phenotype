"""Central configuration. Every pipeline stage imports from here.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Raw data source
# Dataset: WISDM v1.1 - Kwapisz, Weiss & Moore (2010), "Activity Recognition using Cell Phone Accelerometers", SIGKDD Explorations 12(2).
# https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz
RAW_FILENAME = "WISDM_ar_v1.1_raw.txt"
RAW_PATH = RAW_DIR / RAW_FILENAME

RAW_MIRRORS: tuple[tuple[str, str | None], ...] = (
    (
        "https://raw.githubusercontent.com/brangerbriz/machine-learning-docs/master/data/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt",
        "6804c402a6629887b3ec353bb45acc44"
    ),
    (
        "https://raw.githubusercontent.com/curiousily/TensorFlow-on-Android-for-Human-Activity-Recognition-with-LSTMs/master/data/WISDM_ar_v1.1_raw.txt",
        None
    )
)

# Stage-1 (ETL) outputs
CLEAN_PARQUET_PATH = PROCESSED_DIR / "clean.parquet"
ETL_REPORT_PATH = PROCESSED_DIR / "etl_report.json"

EXPECTED_CLEAN_ROWS = 1_098_208

# Dataset constants
# Alphabetical; the tuple index is the class id.
ACTIVITIES: tuple[str, ...] = (
    "Downstairs",
    "Jogging",
    "Sitting",
    "Standing",
    "Upstairs",
    "Walking",
)
CLASS_COUNT = len(ACTIVITIES)

SAMPLE_RATE_HZ = 20  # nominal accelerometer rate; measured median dt ≈ 50 ms

# Offline copy of the raw file (gzip).
ARCHIVE_GZIP_PATH = PROJECT_ROOT / "archive" / "WISDM_ar_v1.1_raw.txt.gz"

# Stage-2 (feature engineering) parameters
WINDOW_SECONDS = 10
WINDOW_SIZE = WINDOW_SECONDS * SAMPLE_RATE_HZ  # 200 samples (~18 gait cycles)
WINDOW_STRIDE = 100    # 50% overlap; leak-free because the split is by subject
GAP_NS = 1_000_000_000  # >1 s between valid timestamps starts a new segment

# The recorded axes are the model's input channels; 
# the tuple index is the channel id in windows[window, time_step, channel].
SENSOR_AXES: tuple[str, ...] = ("acceleration_x", "acceleration_y", "acceleration_z")
CHANNELS: tuple[str, ...] = SENSOR_AXES
CHANNEL_COUNT = len(CHANNELS)

SPLIT_SEED = 60
USER_SPLIT_COUNTS = (24, 6, 6)  # train / validation / test subjects, disjoint

WINDOWS_NPZ_PATH = PROCESSED_DIR / "windows.npz"
FEATURES_METADATA_PATH = PROCESSED_DIR / "features_meta.json"

# Stage-4 (training) output, read by Stages 5 and 6 and by the serving platform
CHECKPOINT_PATH = MODELS_DIR / "model.pt"

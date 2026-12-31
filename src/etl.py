"""Stage 1 - ETL: raw accelerometer text → validated, typed Parquet.
Anomalies in the pinned file (``etl_report.json``).

The raw file is a single ';'-terminated stream that only loosely resembles a CSV. 
This stage repairs what is recoverable, drops what is not, and refuses to continue if the result violates the contract 
in ``validate()``.

Anomalies in the pinned file (all counts land in ``etl_report.json``):
  * several records glued onto one physical line (split on ';', not '\\n')
  * records with a trailing comma before the ';' - parsed as 7 fields with an empty tail; 
    the 6 real values are intact, so these rows are recovered
  * unparseable numeric fields - dropped
  * zero timestamps (~1.2%) and timestamp collisions (~5% of rows share a timestamp with another row of the same 
    subject/activity) - kept: sample order is defined by file order, never by sorting on timestamps (a sort has no key 
    for the zeros and no order for the collisions); timestamps are used downstream only to detect recording gaps. 
    The report counts both, plus how often valid timestamps run backwards in file order (12 steps of 1.09 M).

Outputs: 
  data/processed/clean.parquet
  data/processed/etl_report.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from src.config import (
    ACTIVITIES,
    ARCHIVE_GZIP_PATH,
    CLEAN_PARQUET_PATH,
    ETL_REPORT_PATH,
    EXPECTED_CLEAN_ROWS,
    PROCESSED_DIR,
    RAW_DIR,
    RAW_MIRRORS,
    RAW_PATH,
    SAMPLE_RATE_HZ
)

# Contract for the stage output
CLEAN_SCHEMA: dict[str, pl.DataType] = {
    "row_id": pl.UInt32,        # record index in the raw stream
    "user": pl.Int32,           # subject id, 1..36
    "activity": pl.Enum(ACTIVITIES),
    "timestamp_ns": pl.Int64,   # device uptime in nanoseconds (0 means missing)
    # m/s^2, gravity included, sensor clips at ±2g
    "acceleration_x": pl.Float32,
    "acceleration_y": pl.Float32,
    "acceleration_z": pl.Float32
}

def md5_of_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def restore_from_archive(pinned_md5: str | None) -> bool:
    """Decompress the offline archive into RAW_PATH; verify against the pin."""
    if not ARCHIVE_GZIP_PATH.exists():
        raise RuntimeError(f"no offline archive at {ARCHIVE_GZIP_PATH}")
    print(f"[etl] restoring raw file from offline archive: {ARCHIVE_GZIP_PATH}")
    with gzip.open(ARCHIVE_GZIP_PATH, "rb") as source, RAW_PATH.open("wb") as destination:
        shutil.copyfileobj(source, destination)
    actual_md5 = md5_of_file(RAW_PATH)
    verified = actual_md5 == pinned_md5
    print(f"[etl] restored {RAW_PATH.stat().st_size:,} bytes, md5 {actual_md5} "
          f"({'matches pin' if verified else 'differs from pin'})")
    return verified


def download_raw(offline: bool = False) -> bool:
    """Ensure RAW_PATH exists. Return True if its md5 matches the pin.

    Order: existing file → online mirrors (checksum-verified) → offline archive. 
    With offline=True the network is never touched.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pinned_md5 = RAW_MIRRORS[0][1]

    if RAW_PATH.exists():
        verified = md5_of_file(RAW_PATH) == pinned_md5
        state = "matches pin" if verified else "differs from pin"
        print(f"[etl] raw file present, md5 {state}: {RAW_PATH}")
        return verified
    
    if offline:
        return restore_from_archive(pinned_md5)

    last_error: Exception | None = None
    
    for url, expected_md5 in RAW_MIRRORS:
        for attempt in range(1, 4):
            partial_path = RAW_PATH.with_suffix(".part")
            try:
                print(f"[etl] downloading (attempt {attempt}): {url}")
                urllib.request.urlretrieve(url, partial_path)
                actual_md5 = md5_of_file(partial_path)
                if expected_md5 is not None and actual_md5 != expected_md5:
                    raise IOError(
                        f"md5 mismatch: got {actual_md5}, want {expected_md5}"
                    )
                partial_path.rename(RAW_PATH)
                print(f"[etl] downloaded {RAW_PATH.stat().st_size:,} bytes, "
                        f"md5 {actual_md5}")
                return actual_md5 == pinned_md5
            except Exception as error:
                last_error = error
                partial_path.unlink(missing_ok=True)
                print(f"[etl] failed: {error}")
                time.sleep(2**attempt)
    
    print(f"[etl] all mirrors failed ({last_error}); "
              "falling back to the offline archive")
        
    return restore_from_archive(pinned_md5)


def parse_raw(path: Path) -> tuple[pl.DataFrame, dict]:
    """Raw text → clean typed DataFrame + parsing statistics.

    Every repair is a Polars expression (fully vectorized).
    """
    # One physical line per row; '\x01' never occurs, so nothing is split yet.
    lines = pl.read_csv(
        path,
        has_header=False,
        separator="\x01",
        quote_char=None,
        new_columns=["line"],
        infer_schema=False,
    )  # rows: ~1,098,210 physical lines
    physical_line_count = lines.height
    glued_line_count = lines.select(
        (pl.col("line").str.count_matches(";") > 1).sum()
    ).item()

    # Logical records: ';' is the true terminator. row_id freezes stream order before any repair, so downstream windowing has an explicit sort anchor.
    records = (
        lines.lazy()
        .with_columns(pl.col("line").str.split(";"))
        .explode("line", empty_as_null=True)
        .with_columns(pl.col("line").str.strip_chars(" \t\r\n"))
        .filter(pl.col("line").is_not_null() & (pl.col("line") != ""))
        .with_row_index("row_id")
        .with_columns(fields=pl.col("line").str.split(","))
        .with_columns(field_count=pl.col("fields").list.len())
        .collect()
    )  # rows: ~1,098,209 logical records
    record_count = records.height

    records_by_field_count = dict(records.group_by("field_count").len().iter_rows())
    six_field_record_count = records_by_field_count.get(6, 0)

    # Repairable: exactly one trailing empty field (a comma before the ';').
    has_usable_shape = (pl.col("field_count") == 6) | (
        (pl.col("field_count") == 7)
        & (pl.col("fields").list.get(6, null_on_oob=True) == "")
    )

    parsed = (
        records.lazy()
        .filter(has_usable_shape)
        .with_columns(
            user=pl.col("fields").list.get(0).cast(pl.Int32, strict=False),
            activity=pl.col("fields").list.get(1),
            timestamp_ns=pl.col("fields")
            .list.get(2)
            .cast(pl.Int64, strict=False),
            acceleration_x=pl.col("fields").list.get(3).cast(pl.Float32, strict=False),
            acceleration_y=pl.col("fields").list.get(4).cast(pl.Float32, strict=False),
            acceleration_z=pl.col("fields").list.get(5).cast(pl.Float32, strict=False),
        )
        .select(*CLEAN_SCHEMA)
        .collect()
    )  # rows: valid-shaped records, numeric fields may still be null
    recovered_count = parsed.height - six_field_record_count
    unrecoverable_count = record_count - parsed.height

    clean = parsed.drop_nulls()  # drops records with unparseable fields
    null_dropped_count = parsed.height - clean.height

    # The activity domain must be checked before the Enum cast (which would throw an opaque error on a stray label).
    unexpected_labels = set(clean["activity"].unique().to_list()) - set(ACTIVITIES)
    if unexpected_labels:
        raise ValueError(f"unexpected activity labels in raw data: {unexpected_labels}")
    clean = clean.with_columns(pl.col("activity").cast(pl.Enum(ACTIVITIES)))

    # Timestamp evidence for the order-based design (all rows are kept):
    #   zero_timestamps_kept       rows without a timestamp - a sort has no key
    #   timestamp_collisions_kept  rows sharing a timestamp with another row of the same subject/activity - a sort has no order
    #   backward_timestamp_steps   valid timestamps that decrease between consecutive rows of a subject in file order;
    #                              if this were large, file order would be suspect
    valid_timestamps = clean.filter(
        pl.col("timestamp_ns") > 0
    )  # file order preserved

    stats = {
        "physical_lines": physical_line_count,
        "glued_multi_record_lines": glued_line_count,
        "logical_records": record_count,
        "records_6_field": six_field_record_count,
        "records_trailing_comma_recovered": recovered_count,
        "records_unrecoverable_dropped": unrecoverable_count,
        "records_null_field_dropped": null_dropped_count,
        "rows_final": clean.height,
        "zero_timestamps_kept": clean.height - valid_timestamps.height,
        "timestamp_collisions_kept": valid_timestamps.height - valid_timestamps.unique(
            subset=["user", "activity", "timestamp_ns"]
        ).height,
        "backward_timestamp_steps": valid_timestamps.select(
            (pl.col("timestamp_ns").diff().over("user") < 0).sum()
        ).item()
    }
    
    return clean, stats


def sampling_stats(frame: pl.DataFrame) -> dict:
    """Sampling-interval stats from valid timestamps, per subject."""
    measured = (
        frame.lazy()
        .filter(pl.col("timestamp_ns") > 0)
        .sort(["user", "timestamp_ns"])
        .with_columns(
            interval_ms=pl.col("timestamp_ns").diff().over("user")
            / 1e6
        )
        .filter(pl.col("interval_ms") > 0)
        .select(
            median_interval_ms=pl.col("interval_ms").median(),
            fraction_of_gaps_over_1s=(
                pl.col("interval_ms") > 1_000
            ).mean(),
        )
        .collect()
    )
    return {
        name: round(value, 4)
        for name, value in measured.row(0, named=True).items()
    }


def class_balance(frame: pl.DataFrame) -> dict:
    counts = (
        frame.group_by("activity")
        .len()
        .sort("len", descending=True)
        .with_columns(
            (100 * pl.col("len") / frame.height).round(2).alias("percent")
        )
    )
    return {
        activity: {"rows": rows, "percent": percent}
        for activity, rows, percent in counts.iter_rows()
    }


def validate(frame: pl.DataFrame, md5_verified: bool, stats: dict) -> None:
    """Output contract. An AssertionError here means: do not train."""
    assert dict(frame.schema) == CLEAN_SCHEMA, f"schema drift: {dict(frame.schema)}"
    assert frame.null_count().sum_horizontal().item() == 0, "nulls in clean output"

    subjects = frame["user"]
    assert subjects.n_unique() == 36, f"expected 36 subjects, got {subjects.n_unique()}"
    assert subjects.min() >= 1 and subjects.max() <= 36, "subject id out of range"

    assert frame["timestamp_ns"].min() >= 0, "negative timestamp"

    # WINDOW_SIZE = WINDOW_SECONDS * SAMPLE_RATE_HZ assumes this rate; 
    # a file sampled differently would silently change what a window means.
    expected_interval_ms = 1000 / SAMPLE_RATE_HZ    # 50 ms at 20 Hz
    measured_interval_ms = stats["median_interval_ms"]
    assert abs(measured_interval_ms - expected_interval_ms) < 5, (
        f"median sampling interval {measured_interval_ms} ms is not the nominal "
        f"{expected_interval_ms} ms - WINDOW_SIZE assumes "
        f"{SAMPLE_RATE_HZ} Hz"
    )

    peak_acceleration = frame.select(
        pl.max_horizontal(
            pl.col("acceleration_x", "acceleration_y", "acceleration_z").abs().max()
        )
    ).item()
    assert peak_acceleration < 25.0, (
        f"|acceleration| = {peak_acceleration} exceeds the ±2g sensor envelope"
    )

    assert set(frame["activity"].unique().to_list()) == set(ACTIVITIES)

    if md5_verified:
        assert frame.height == EXPECTED_CLEAN_ROWS, (
            f"pinned raw file must yield exactly {EXPECTED_CLEAN_ROWS:,} rows, "
            f"got {frame.height:,} - parsing behavior changed"
        )
    else:
        assert frame.height > 1_000_000, f"implausibly few rows: {frame.height:,}"


def main(arg_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1 - raw WISDM text → clean Parquet"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="never touch the network; restore the raw file from archive/",
    )
    arguments = parser.parse_args(arg_list)

    start_time = time.perf_counter()
    md5_verified = download_raw(offline=arguments.offline)

    frame, stats = parse_raw(RAW_PATH)
    stats |= sampling_stats(frame)
    stats["class_balance"] = class_balance(frame)
    stats["md5_verified"] = md5_verified

    validate(frame, md5_verified, stats)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(CLEAN_PARQUET_PATH, compression="zstd", statistics=True)
    stats["output_parquet"] = str(CLEAN_PARQUET_PATH)
    stats["output_bytes"] = CLEAN_PARQUET_PATH.stat().st_size
    stats["elapsed_s"] = round(time.perf_counter() - start_time, 2)
    stats["generated_at_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    ETL_REPORT_PATH.write_text(json.dumps(stats, indent=2) + "\n")

    print("\n[etl] data-quality report")
    for name, value in stats.items():
        if name == "class_balance":
            print(f"  {name}:")
            for activity, row in value.items():
                print(f"    {activity:<11} {row['rows']:>9,}  {row['percent']:>6.2f}%")
        else:
            print(f"  {name:<34} {value}")
    print(f"\n[etl] OK - wrote {CLEAN_PARQUET_PATH} and {ETL_REPORT_PATH}")


if __name__ == "__main__":
    main()

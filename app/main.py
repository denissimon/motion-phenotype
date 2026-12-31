"""Stage 6 - Inference console: the model behind an HTTP API, and a page that reads it.

What it serves:

  POST /predict
        one raw window of 200 samples per axis → label and class probabilities
  GET  /subjects
        the six held-out subjects
  GET  /subjects/{user_id}/timeline
        every window of one recording: predicted vs true label, time and bouts per activity
  GET  /subjects/{user_id}/windows/{window_index}
        the raw samples of one window, in the body /predict expects
  GET  /model, GET /healthz
        model version and backend; liveness
  GET  /
        the console page (app/static/)

Inference runs in PyTorch, in process, through the functions Stage 5 evaluates with: normalize() from src/dataset.py 
and transformer_probs() from src/evaluate.py. The console therefore cannot drift from the evaluated model:
there is no second copy of the math and no second model file.

Only the test subjects are shown. They are the people the model never saw in training, 
and their recordings carry labels, which is what lets the console put the model's answer next to the truth.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, NamedTuple

import numpy as np
import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat

from src.config import (
    ACTIVITIES,
    CLASS_COUNT,
    SAMPLE_RATE_HZ,
    SENSOR_AXES,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    WINDOWS_NPZ_PATH
)

from src.dataset import normalize
from src.evaluate import build_model, load_checkpoint, transformer_probs
from src.model import HARTransformer, count_parameters

MODEL_BACKEND = "torch"
STATIC_DIR = Path(__file__).parent / "static"
# A window is 10 s long and a new one starts every 5 s, so each prediction
# accounts for the 5 s since the previous one. Durations are window counts x 5 s.
SECONDS_PER_WINDOW = WINDOW_STRIDE / SAMPLE_RATE_HZ


class ConsoleState(NamedTuple):
    checkpoint: dict
    model: HARTransformer
    windows: np.ndarray         # Shape: [held_out_windows, 200, 3] raw m/s²
    labels: np.ndarray          # Shape: [held_out_windows] true class index
    users: np.ndarray           # Shape: [held_out_windows]
    starts_segment: np.ndarray  # Shape: [held_out_windows] bool: first window after a break
    probabilities: np.ndarray   # Shape: [held_out_windows, 6]


def predict_probs(
    model: HARTransformer, checkpoint: dict, raw_windows: np.ndarray
) -> np.ndarray:
    """Raw windows in m/s² → class probabilities, on the path Stage 5 evaluates.

    raw_windows - Shape: [windows, 200, 3]. Returns - Shape: [windows, 6].
    """
    # The checkpoint carries the train-only norm_mean and norm_std itself.
    normalized = normalize(raw_windows, checkpoint)                 # Shape: [windows, 200, 3]
    return transformer_probs(model, torch.from_numpy(normalized))   # Shape: [windows, 6]


def load_state() -> ConsoleState:
    """Load the model and the held-out recordings, and predict every window once."""
    assert WINDOWS_NPZ_PATH.exists(), (
        f"{WINDOWS_NPZ_PATH} is missing: run python -m src.etl and python -m src.features first"
    )
    checkpoint = load_checkpoint()
    model = build_model(checkpoint)
    arrays = np.load(WINDOWS_NPZ_PATH)
    # The checkpoint itself records which subjects the model never trained on.
    held_out = np.isin(arrays["user"], checkpoint["split_users"]["test"])  # Shape: [windows]
    windows = arrays["X"][held_out]                         # Shape: [2267, 200, 3]
    start_rows = arrays["start_row_id"][held_out].astype(np.int64)        # Shape: [2267]
    # Consecutive windows of one uninterrupted stretch overlap by half, so their start rows are less than a window apart; 
    # anything else is a break in the recording (a pause, a new activity block, the next subject).
    starts_segment = np.concat(
        ([True], np.diff(start_rows) >= WINDOW_SIZE)
    )                                                       # Shape: [2267]
    return ConsoleState(
        checkpoint=checkpoint,
        model=model,
        windows=windows,
        labels=arrays["y"][held_out],
        users=arrays["user"][held_out],
        starts_segment=starts_segment,
        probabilities=predict_probs(model, checkpoint, windows)
    )


def seconds_per_activity(labels: np.ndarray) -> np.ndarray:
    """Time attributed to each class. labels - Shape: [windows]. Returns - Shape: [6]."""
    return np.bincount(labels, minlength=CLASS_COUNT) * SECONDS_PER_WINDOW


def bouts_per_activity(labels: np.ndarray, starts_segment: np.ndarray) -> np.ndarray:
    """Number of uninterrupted stretches of each class. Returns - Shape: [6].

    A bout begins where the label changes or where the recording was interrupted.
    """
    label_changes = np.concat(([True], labels[1:] != labels[:-1]))  # Shape: [windows]
    starts_bout = label_changes | starts_segment                    # Shape: [windows]
    return np.bincount(labels[starts_bout], minlength=CLASS_COUNT)


# The application -------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.console = load_state()   # once, before the first request
    yield


app = FastAPI(title="motion-phenotype console", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def console_state(request: Request) -> ConsoleState:
    return request.app.state.console


State = Annotated[ConsoleState, Depends(console_state)]
Axis = Annotated[list[FiniteFloat], Field(min_length=WINDOW_SIZE, max_length=WINDOW_SIZE)]


class WindowRequest(BaseModel):
    """One raw window: 200 samples per axis at 20 Hz, in m/s², oldest first."""

    acceleration_x: Axis
    acceleration_y: Axis
    acceleration_z: Axis


class Prediction(BaseModel):
    label: str
    confidence: float
    proba: dict[str, float]      # one entry per activity, in ACTIVITIES order
    model_backend: str
    model_version: str
    latency_ms: float


def subject_indices(state: ConsoleState, user_id: int) -> np.ndarray:
    """Positions of one subject's windows, in recording order. Shape: [subject_windows]."""
    indices = np.flatnonzero(state.users == user_id)
    if indices.size == 0:
        raise HTTPException(404, f"subject {user_id} is not one of the held-out subjects")
    return indices


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_card(state: State) -> dict:
    return {
        "model_backend": MODEL_BACKEND,
        "model_version": state.checkpoint["generated_at_utc"],
        "parameters": count_parameters(state.model),
        "activities": list(ACTIVITIES),
        "channels": state.checkpoint["channels"],
        "window_size": WINDOW_SIZE,
        "sample_rate_hz": SAMPLE_RATE_HZ
    }


@app.post("/predict")
def predict(window: WindowRequest, state: State) -> Prediction:
    raw_window = np.asarray(
        [getattr(window, axis) for axis in SENSOR_AXES], dtype=np.float32
    ).T[np.newaxis]                                         # Shape: [1, 200, 3]
    start_time = time.perf_counter()
    probabilities = predict_probs(state.model, state.checkpoint, raw_window)[0]  # Shape: [6]
    latency_ms = (time.perf_counter() - start_time) * 1e3
    best_class = int(probabilities.argmax())
    return Prediction(
        label=ACTIVITIES[best_class],
        confidence=float(probabilities[best_class]),
        proba=dict(zip(ACTIVITIES, probabilities.tolist())),
        model_backend=MODEL_BACKEND,
        model_version=state.checkpoint["generated_at_utc"],
        latency_ms=round(latency_ms, 1)
    )


@app.get("/subjects")
def subjects(state: State) -> list[dict]:
    user_ids, window_counts = np.unique(state.users, return_counts=True)
    return [
        {
            "user_id": int(user_id),
            "windows": int(window_count),
            "recorded_s": float(window_count * SECONDS_PER_WINDOW)
        }
        for user_id, window_count in zip(user_ids, window_counts)
    ]


@app.get("/subjects/{user_id}/timeline")
def timeline(user_id: int, state: State) -> dict:
    indices = subject_indices(state, user_id)
    probabilities = state.probabilities[indices]            # Shape: [subject_windows, 6]
    predicted = probabilities.argmax(axis=1)                # Shape: [subject_windows]
    true = state.labels[indices]                            # Shape: [subject_windows]
    starts_segment = state.starts_segment[indices]          # Shape: [subject_windows]

    predicted_s, true_s = seconds_per_activity(predicted), seconds_per_activity(true)
    predicted_bouts = bouts_per_activity(predicted, starts_segment)
    true_bouts = bouts_per_activity(true, starts_segment)
    return {
        "user_id": user_id,
        "seconds_per_window": SECONDS_PER_WINDOW,
        "accuracy": float((predicted == true).mean()),
        "predicted_labels": [ACTIVITIES[class_index] for class_index in predicted],
        "true_labels": [ACTIVITIES[class_index] for class_index in true],
        "confidences": probabilities.max(axis=1).astype(np.float64).round(4).tolist(),
        "activities": [
            {
                "activity": activity,
                "predicted_s": float(predicted_s[class_index]),
                "true_s": float(true_s[class_index]),
                "predicted_bouts": int(predicted_bouts[class_index]),
                "true_bouts": int(true_bouts[class_index])
            }
            for class_index, activity in enumerate(ACTIVITIES)
        ]
    }


@app.get("/subjects/{user_id}/windows/{window_index}")
def window(user_id: int, window_index: int, state: State) -> dict:
    indices = subject_indices(state, user_id)
    if not 0 <= window_index < indices.size:
        raise HTTPException(404, f"subject {user_id} has windows 0 to {indices.size - 1}")
    position = indices[window_index]
    raw_window = state.windows[position]                    # Shape: [200, 3]
    return {
        **{axis: raw_window[:, channel].tolist() for channel, axis in enumerate(SENSOR_AXES)},
        "true_label": ACTIVITIES[state.labels[position]]
    }


@app.get("/", include_in_schema=False)
def console_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

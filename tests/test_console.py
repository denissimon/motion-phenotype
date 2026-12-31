"""Stage 6 - the console's API, checked against the evaluation it must agree with.

The console adds no model math of its own, so the tests are about agreement: a window sent to /predict gets the answer 
the timeline shows for it, the six recordings together reproduce the accuracy in models/evaluation_report.json,
and every window of a recording is accounted for in the per-activity times.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import SECONDS_PER_WINDOW, app, bouts_per_activity, seconds_per_activity
from src.config import ACTIVITIES, SENSOR_AXES, WINDOW_SIZE
from src.evaluate import EVALUATION_PATH


@pytest.fixture(scope="module")
def client():
    # Entering the client runs the lifespan: the model and the recordings load once.
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def evaluation_report() -> dict:
    return json.loads(EVALUATION_PATH.read_text())


def test_model_card_names_the_backend_and_the_class_order(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    model_card = client.get("/model").json()
    assert model_card["model_backend"] == "torch"
    assert model_card["activities"] == list(ACTIVITIES)
    assert model_card["window_size"] == WINDOW_SIZE


def test_only_the_held_out_subjects_are_served(client, evaluation_report):
    subjects = client.get("/subjects").json()
    assert [subject["user_id"] for subject in subjects] == evaluation_report["subjects"]
    assert sum(subject["windows"] for subject in subjects) == evaluation_report["windows"]

    training_subject = 1
    assert training_subject not in evaluation_report["subjects"]
    assert client.get(f"/subjects/{training_subject}/timeline").status_code == 404


def test_predict_gives_the_answer_the_timeline_shows(client):
    """The page fetches a raw window and posts it back; both paths must agree."""
    user_id, window_index = 20, 123
    timeline = client.get(f"/subjects/{user_id}/timeline").json()
    window = client.get(f"/subjects/{user_id}/windows/{window_index}").json()
    assert window["true_label"] == timeline["true_labels"][window_index]

    prediction = client.post(
        "/predict", json={axis: window[axis] for axis in SENSOR_AXES}
    ).json()
    assert prediction["label"] == timeline["predicted_labels"][window_index]
    assert prediction["confidence"] == pytest.approx(
        timeline["confidences"][window_index], abs=1e-4
    )
    assert list(prediction["proba"]) == list(ACTIVITIES)
    assert sum(prediction["proba"].values()) == pytest.approx(1.0, abs=1e-5)
    assert prediction["model_backend"] == "torch"


def test_predict_rejects_a_window_that_is_not_200_samples_per_axis(client):
    window = client.get("/subjects/13/windows/0").json()
    body = {axis: window[axis] for axis in SENSOR_AXES}

    too_short = dict(body, acceleration_x=body["acceleration_x"][:-1])
    assert client.post("/predict", json=too_short).status_code == 422

    missing_axis = {axis: body[axis] for axis in SENSOR_AXES[:2]}
    assert client.post("/predict", json=missing_axis).status_code == 422

    assert client.get("/subjects/13/windows/100000").status_code == 404


def test_timelines_reproduce_the_evaluated_accuracy(client, evaluation_report):
    correct, total = 0, 0
    for user_id in evaluation_report["subjects"]:
        timeline = client.get(f"/subjects/{user_id}/timeline").json()
        matches = np.array(timeline["predicted_labels"]) == np.array(timeline["true_labels"])
        assert timeline["accuracy"] == pytest.approx(matches.mean())
        correct += int(matches.sum())
        total += len(matches)
    recorded = evaluation_report["results"]["transformer"]["accuracy"]
    assert correct / total == pytest.approx(recorded, abs=1e-4)


def test_every_window_is_counted_in_the_activity_times(client):
    timeline = client.get("/subjects/19/timeline").json()
    recorded_s = len(timeline["true_labels"]) * SECONDS_PER_WINDOW
    assert timeline["seconds_per_window"] == SECONDS_PER_WINDOW == 5.0
    assert [row["activity"] for row in timeline["activities"]] == list(ACTIVITIES)
    for source in ("predicted", "true"):
        assert sum(row[f"{source}_s"] for row in timeline["activities"]) == recorded_s
        for row in timeline["activities"]:
            # An activity has bouts exactly when it has time.
            assert (row[f"{source}_bouts"] > 0) == (row[f"{source}_s"] > 0)


def test_bouts_end_at_label_changes_and_at_breaks_in_the_recording():
    walking, jogging = ACTIVITIES.index("Walking"), ACTIVITIES.index("Jogging")
    labels = np.array([walking, walking, walking, jogging, jogging, walking])
    uninterrupted = np.array([True, False, False, False, False, False])
    paused_once = np.array([True, False, True, False, False, False])

    assert seconds_per_activity(labels)[walking] == 4 * SECONDS_PER_WINDOW
    assert bouts_per_activity(labels, uninterrupted)[[walking, jogging]].tolist() == [2, 1]
    # A pause inside the first walking stretch splits it into two bouts.
    assert bouts_per_activity(labels, paused_once)[[walking, jogging]].tolist() == [3, 1]


def test_console_page_and_its_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    for asset in ("console.css", "console.js"):
        assert f"/static/{asset}" in page.text
        assert client.get(f"/static/{asset}").status_code == 200

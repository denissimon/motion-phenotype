"""Run one architecture experiment with the production training functions.

An experiment is a name plus a ModelConfig. Data, optimizer, schedule, early stopping and metrics come 
from src/train.py unchanged, so an experiment differs from the main run in the architecture only.

Outputs:
  experiments/results/<name>.json      metrics + history
  data/experiments/<name>/model.pt     checkpoint
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable

import torch

from src.config import DATA_DIR, PROJECT_ROOT
from src.dataset import HARData, load_data
from src.model import ModelConfig, count_parameters
from src.train import TrainConfig, build_checkpoint, train_baseline, train_transformer

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
CHECKPOINT_DIR = DATA_DIR / "experiments"


def run_experiment(
    name: str,
    model_config: ModelConfig,
    config: TrainConfig = TrainConfig(),
    loader: Callable[[], HARData] = load_data
) -> dict:
    start_time = time.perf_counter()
    data = loader()
    print(f"[{name}] {model_config.to_dict()}")

    baseline, baseline_metrics = train_baseline(data, config)
    model, validation_metrics, history = train_transformer(data, config, model_config)
    checkpoint = build_checkpoint(
        model, data, config, validation_metrics, baseline, baseline_metrics, history
    )

    checkpoint_path = CHECKPOINT_DIR / name / "model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)

    report = {
        "experiment": name,
        "params": count_parameters(model),
        "model_config": model_config.to_dict(),
        "train_config": checkpoint["train_config"],
        "best_epoch": max(
            history, key=lambda entry: entry["val_macro_f1"]
        )["epoch"],
        "val_metrics": validation_metrics,
        "baseline_val_metrics": baseline_metrics,
        "history": history,
        "elapsed_s": round(time.perf_counter() - start_time, 1),
        "generated_at_utc": checkpoint["generated_at_utc"]
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\n[{name}] validation macro_f1 {validation_metrics['macro_f1']:.4f} "
        f"(epoch {report['best_epoch']}) vs baseline "
        f"{baseline_metrics['macro_f1']:.4f}  -> {RESULTS_DIR / f'{name}.json'}"
    )
    return report

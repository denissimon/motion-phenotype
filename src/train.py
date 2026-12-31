"""Stage 4 - Training: the HAR transformer + the logistic baseline.

Two models are trained on the same subject-wise splits:

  * HARTransformer on raw windows [batch, 200, 3]: AdamW, cosine learning-rate schedule, 
    class-weighted cross-entropy with label smoothing, early stopping on validation macro-F1.
  * Baseline: multinomial logistic regression == nn.Linear(12, 6) over the per-window summary 
    stats (mean/std/min/max x 3 channels). It sees no temporal order, so the transformer's margin 
    over it isolates the value of temporal modelling.

The checkpoint is self-contained: weights, model config, normalization stats, class names, the baseline, 
and the training history - everything inference needs. The architecture experiments that led to this configuration
live in experiments/ and reuse the functions below with their own ModelConfig.

Note: the TEST split is never touched here. Only src/evaluate.py, the console (app/main.py) and the tests read it.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import (
    ACTIVITIES, 
    CHANNELS, 
    CHECKPOINT_PATH,
    CLASS_COUNT, 
    MODELS_DIR
)

from src.dataset import HARData, load_data
from src.metrics import summarize
from src.model import (
    HARTransformer,
    ModelConfig,
    count_parameters,
    stats_feature_names,
    window_stats
)

REPORT_PATH = MODELS_DIR / "training_report.json"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 7
    batch_size: int = 64
    max_epochs: int = 80
    patience: int = 15    # generous: validation macro-F1 is noisy (108 minority)
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    gradient_clip: float = 1.0
    dropout: float = 0.15
    label_smoothing: float = 0.05
    baseline_learning_rate: float = 5e-2
    baseline_steps: int = 500   # full-batch steps; 12→6 parameters converge fast


def make_data_loaders(
    data: HARData, config: TrainConfig
) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(config.seed)
    return {
        "train": DataLoader(
            data.datasets["train"],
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False
        ),
        "val": DataLoader(data.datasets["val"], batch_size=256, shuffle=False)
    }


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (true_labels, predicted_labels, probabilities) for a loader."""
    model.eval()
    batch_probabilities, batch_labels = [], []
    for windows, labels in loader:
        logits = model(windows)                      # Shape: [batch, 6]
        batch_probabilities.append(torch.softmax(logits, dim=1))
        batch_labels.append(labels)
    probabilities = torch.cat(batch_probabilities).numpy()   # Shape: [windows, 6]
    true_labels = torch.cat(batch_labels).numpy()            # Shape: [windows]
    return true_labels, probabilities.argmax(axis=1), probabilities


def train_transformer(
    data: HARData, config: TrainConfig, model_config: ModelConfig
) -> tuple[HARTransformer, dict, list[dict]]:
    """Train one transformer; return (best model, validation metrics, history)."""
    # Seed right here so the initialization does not depend on what ran before.
    torch.manual_seed(config.seed)
    
    loaders = make_data_loaders(data, config)
    
    model = HARTransformer(model_config)
    
    if model_config.stats_fusion:
        train_windows, _ = data.datasets["train"].tensors  # [windows, 200, channels]
        model.fit_stats_normalization(train_windows)
    loss_function = nn.CrossEntropyLoss(
        weight=data.class_weights, label_smoothing=config.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=config.learning_rate / 30
    )

    best = {"macro_f1": -1.0, "epoch": -1, "state": None}
    history: list[dict] = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        epoch_loss, batch_count = 0.0, 0
        for windows, labels in loaders["train"]:   # [batch, 200, 3], [batch]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(windows), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1
        scheduler.step()

        true_labels, predicted_labels, probabilities = predict(model, loaders["val"])
        validation = summarize(true_labels, predicted_labels, probabilities)
        history.append({
            "epoch": epoch,
            "train_loss": round(epoch_loss / batch_count, 4),
            "val_macro_f1": validation["macro_f1"],
            "val_accuracy": validation["accuracy"],
            "val_log_loss": validation["log_loss"],
            "learning_rate": round(scheduler.get_last_lr()[0], 6),
        })
        marker = ""
        if validation["macro_f1"] > best["macro_f1"] + 1e-4:
            best = {
                "macro_f1": validation["macro_f1"],
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
            marker = "  <- best"
        print(
            f"epoch {epoch:>3}  train_loss {history[-1]['train_loss']:.4f}  "
            f"val_macro_f1 {validation['macro_f1']:.4f}  "
            f"val_acc {validation['accuracy']:.4f}{marker}"
        )
        if epoch - best["epoch"] >= config.patience:
            print(f"early stop: no validation gain for {config.patience} epochs")
            break

    model.load_state_dict(best["state"])
    true_labels, predicted_labels, probabilities = predict(model, loaders["val"])
    return model, summarize(true_labels, predicted_labels, probabilities), history


# Baseline: logistic regression on summary stats ----------------------------

def train_baseline(data: HARData, config: TrainConfig) -> tuple[dict, dict]:
    """Full-batch multinomial logistic regression → (artifact, metrics)."""
    train_windows, train_labels = data.datasets["train"].tensors
    validation_windows, validation_labels = data.datasets["val"].tensors
    train_features = window_stats(train_windows)         # Shape: [6163, 12]
    validation_features = window_stats(validation_windows)  # Shape: [1898, 12]

    # Fit/transform discipline again, one level up: standardize the features
    # with TRAIN stats only (stored for test and serving reuse).
    feature_mean = train_features.mean(dim=0)                # Shape: [12]
    feature_std = train_features.std(dim=0)                  # Shape: [12]
    train_features = (train_features - feature_mean) / feature_std
    validation_features = (validation_features - feature_mean) / feature_std

    torch.manual_seed(config.seed)
    linear = nn.Linear(train_features.shape[1], CLASS_COUNT)  # 78 params - the model
    loss_function = nn.CrossEntropyLoss(weight=data.class_weights)
    optimizer = torch.optim.Adam(linear.parameters(), lr=config.baseline_learning_rate)
    for _step in range(config.baseline_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_function(linear(train_features), train_labels).backward()
        optimizer.step()

    with torch.no_grad():
        probabilities = torch.softmax(
            linear(validation_features), dim=1
        ).numpy()                                             # Shape: [1898, 6]
    metrics = summarize(
        validation_labels.numpy(), probabilities.argmax(axis=1), probabilities
    )
    artifact = {
        "state_dict": linear.state_dict(),
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "feature_names": list(
            stats_feature_names(data.metadata.get("channels", CHANNELS))
        )
    }
    return artifact, metrics


# Checkpoint -----------------------------------------------------------------

def build_checkpoint(
    model: HARTransformer,
    data: HARData,
    config: TrainConfig,
    validation_metrics: dict,
    baseline: dict,
    baseline_metrics: dict,
    history: list[dict],
) -> dict:
    """Everything inference needs, in one file."""
    channels = list(data.metadata.get("channels", CHANNELS))
    return {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "channels": channels,
        "stats_feature_names": list(stats_feature_names(channels)),
        "train_config": asdict(config),
        "activities": list(ACTIVITIES),
        "norm_mean": data.metadata["norm_mean"],
        "norm_std": data.metadata["norm_std"],
        "split_users": data.metadata["split_users"],
        "val_metrics": validation_metrics,
        "baseline": baseline,
        "baseline_val_metrics": baseline_metrics,
        "history": history,
        "torch_version": torch.__version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")
    }


def main() -> None:
    start_time = time.perf_counter()
    
    config = TrainConfig()
    model_config = ModelConfig(dropout=config.dropout)  # stats head (default)
    np.random.seed(config.seed)

    data = load_data()
    baseline, baseline_metrics = train_baseline(data, config)
    print(
        f"baseline: validation macro_f1 {baseline_metrics['macro_f1']:.4f} "
        f"(78 parameters)\n"
    )

    model, validation_metrics, history = train_transformer(data, config, model_config)
    print(
        f"transformer: best validation macro_f1 {validation_metrics['macro_f1']:.4f} "
        f"({count_parameters(model):,} parameters)"
    )

    checkpoint = build_checkpoint(
        model, data, config, validation_metrics, baseline, baseline_metrics, history
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, CHECKPOINT_PATH)

    best_epoch = max(history, key=lambda entry: entry["val_macro_f1"])["epoch"]
    REPORT_PATH.write_text(json.dumps({
        "run": "production",
        "params": count_parameters(model),
        "channels": checkpoint["channels"],
        "model_config": checkpoint["model_config"],
        "train_config": checkpoint["train_config"],
        "best_epoch": best_epoch,
        "val_metrics": validation_metrics,
        "baseline_val_metrics": baseline_metrics,
        "history": history,
        "generated_at_utc": checkpoint["generated_at_utc"],
    }, indent=2) + "\n")

    elapsed = time.perf_counter() - start_time
    print(
        f"\n[train] OK - {CHECKPOINT_PATH} "
        f"({CHECKPOINT_PATH.stat().st_size:,} bytes), {REPORT_PATH}, "
        f"elapsed {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()

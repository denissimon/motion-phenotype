"""Stage 3b - Model: encoder-only transformer with a stats-fusion head.

Data path (shapes tracked at every hop):

    input window                        # Shape: [batch, 200, 3]
      ├─ Linear projection 3→64         # Shape: [batch, 200, 64]
      │  + sinusoidal encoding (buffer) # Shape: [batch, 200, 64]
      │  3 x TransformerEncoderLayer    # Shape: [batch, 200, 64]  (pre-norm, GELU)
      │  final LayerNorm                # Shape: [batch, 200, 64]
      │  mean-pool over time            # Shape: [batch, 64]  ← learned summary
      └─ mean/std/min/max per channel   # Shape: [batch, 12]  ← fixed stats
         standardized with train values # Shape: [batch, 12]
      concat                            # Shape: [batch, 76]
      Dropout + Linear 76→6             # Shape: [batch, 6]  (logits)

Why the head sees the stats (stats_fusion=True, the default): the gravity level and the amplitude range of a window 
are decisive for the static classes, and a pure transformer would have to preserve them through three attention
layers and a mean-pool. Handing the same 12 numbers the logistic baseline uses straight to the head gives the model 
the baseline's solution as a special case (zero the 64 pooled weights) and the pure transformer as another 
(zero the stats weights); attention only has to add what the stats cannot express - temporal order. 
stats_fusion=False reproduces the pure model for ablation.

Design notes:
  * norm_first=True (pre-norm): stable gradients without a warmup schedule.
  * The sinusoidal encoding is a non-persistent buffer: zero parameters, deterministic, 
    so it never needs to live in a checkpoint.
  * The stats standardization constants ARE persistent buffers: they are fit on training windows and must travel 
    with the checkpoint.
  * Mean-pooling (not a classification token): every time step votes.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn

from src.config import (
    CHANNELS, 
    CHANNEL_COUNT, 
    CLASS_COUNT, 
    WINDOW_SIZE
)

# Order-free per-window stats: the baseline's inputs and the fusion path.
# Four stats per channel: 3 channels → 12 features.
STATS = ("mean", "std", "min", "max")


def stats_feature_names(channels: Sequence[str] = CHANNELS) -> tuple[str, ...]:
    return tuple(
        f"{statistic}_{channel}"
        for statistic in STATS
        for channel in channels
    )


def window_stats(windows: torch.Tensor) -> torch.Tensor:
    """[batch, time, channels] → [batch, 4·channels].

    Mean, std, min and max of each channel over time.
    """
    return torch.cat(
        (
            windows.mean(dim=1),
            windows.std(dim=1),
            windows.amin(dim=1),
            windows.amax(dim=1),
        ),
        dim=1
    )                                                # Shape: [batch, 4·channels]


@dataclass(frozen=True)
class ModelConfig:
    input_features: int = CHANNEL_COUNT   # input channels per time step
    class_count: int = CLASS_COUNT        # 6 activities
    max_sequence_length: int = WINDOW_SIZE  # 200 samples per window
    model_dimension: int = 64
    attention_heads: int = 4              # head width = 64 / 4 = 16
    encoder_layers: int = 3
    ffn_dimension: int = 128
    dropout: float = 0.1
    stats_fusion: bool = True        # head sees [pooled 64 | stats 12]

    def to_dict(self) -> dict:
        return asdict(self)


class SinusoidalPositionalEncoding(nn.Module):
    """Classic fixed positional encoding (Vaswani et al. 2017). No parameters."""

    def __init__(self, model_dimension: int, max_sequence_length: int) -> None:
        super().__init__()
        position = torch.arange(max_sequence_length).unsqueeze(1)  # Shape: [length, 1]
        frequency = torch.exp(
            torch.arange(0, model_dimension, 2)
            * (-math.log(10_000.0) / model_dimension)
        )                                            # Shape: [model_dimension / 2]
        encoding = torch.zeros(max_sequence_length, model_dimension)
        encoding[:, 0::2] = torch.sin(position * frequency)   # even dimensions
        encoding[:, 1::2] = torch.cos(position * frequency)   # odd dimensions
        # Non-persistent: deterministic, so it never needs to live in a checkpoint.
        self.register_buffer(
            "encoding", encoding.unsqueeze(0), persistent=False
        )                                    # Shape: [1, length, model_dimension]

    def forward(self, embedded: torch.Tensor) -> torch.Tensor:
        # embedded - Shape: [batch, time, model_dimension]; encoding broadcasts.
        sequence_length = embedded.shape[1]
        return embedded + self.encoding[:, :sequence_length]


class HARTransformer(nn.Module):
    """Encoder-only transformer: one activity logit vector per window."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or ModelConfig()
        assert config.model_dimension % config.attention_heads == 0, (
            "model_dimension must divide evenly into attention_heads"
        )

        self.input_projection = nn.Linear(
            config.input_features, config.model_dimension
        )
        self.positional_encoding = SinusoidalPositionalEncoding(
            config.model_dimension, config.max_sequence_length
        )
        self.embedding_dropout = nn.Dropout(config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dimension,          # library parameter names
            nhead=config.attention_heads,
            dim_feedforward=config.ffn_dimension,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,     # tensors stay [batch, time, dimension] throughout
            norm_first=True,      # pre-norm
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.encoder_layers,
            norm=nn.LayerNorm(config.model_dimension),  # required by pre-norm
            enable_nested_tensor=False,                 # no padding masks exist here
        )

        self.stats_count = len(STATS) * config.input_features if config.stats_fusion else 0
        self.head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.model_dimension + self.stats_count, config.class_count)
        )
        if config.stats_fusion:
            # Standardization of the stats. Identity until fit_stats_normalization() is called with TRAIN windows;
            # persistent so the fitted values ship inside the checkpoint. Shape of both buffers: [4·channels]
            self.register_buffer("stats_mean", torch.zeros(self.stats_count))
            self.register_buffer("stats_std", torch.ones(self.stats_count))

    @torch.no_grad()
    def fit_stats_normalization(self, train_windows: torch.Tensor) -> None:
        """Fit the standardization on training windows [windows, 200, channels]."""
        assert self.config.stats_fusion, "model was built without the stats path"
        features = window_stats(train_windows)       # Shape: [windows, 4·channels]
        self.stats_mean.copy_(features.mean(dim=0))
        self.stats_std.copy_(features.std(dim=0))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # windows - Shape: [batch, time, channels], normalized channels
        hidden = self.input_projection(windows)      # Shape: [batch, time, 64]
        hidden = self.positional_encoding(hidden)    # Shape: [batch, time, 64]
        hidden = self.embedding_dropout(hidden)      # Shape: [batch, time, 64]
        hidden = self.encoder(hidden)                # Shape: [batch, time, 64]
        pooled = hidden.mean(dim=1)                  # Shape: [batch, 64]
        if self.config.stats_fusion:
            stats = window_stats(windows)                        # Shape: [batch, 12]
            stats = (stats - self.stats_mean) / self.stats_std   # Shape: [batch, 12]
            pooled = torch.cat([pooled, stats], dim=1)   # Shape: [batch, 76]
        return self.head(pooled)                     # Shape: [batch, 6] raw logits


def count_parameters(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def layer_audit(model: HARTransformer) -> list[tuple[str, str, int]]:
    """(component, purpose, parameter count) rows - printed after any change."""

    def parameter_count(module: nn.Module) -> int:
        return sum(parameter.numel() for parameter in module.parameters())

    dimension = model.config.model_dimension
    rows = [
        (
            f"input_projection - Linear {model.config.input_features}→{dimension}",
            "lift each raw tri-axial sample into model width",
            parameter_count(model.input_projection)
        ),
        (
            "positional_encoding - sinusoidal buffer",
            "inject time order; makes attention phase-aware",
            0
        ),
        ("embedding_dropout", "regularize the embedded sequence", 0)
    ]
    for layer_index, layer in enumerate(model.encoder.layers):
        attention = parameter_count(layer.self_attn)
        ffn = parameter_count(layer.linear1) + parameter_count(layer.linear2)
        normalizations = parameter_count(layer.norm1) + parameter_count(layer.norm2)
        rows.append((
            f"encoder.layer{layer_index} - attention({model.config.attention_heads} heads)"
            f" + FFN({dimension}→{model.config.ffn_dimension}→{dimension})"
            " + 2xLayerNorm",
            "pairwise comparison of all 200 time steps; per-step nonlinear mixing",
            attention + ffn + normalizations
        ))
    rows.append((
        f"encoder.norm - LayerNorm({dimension})",
        "closing normalization of the pre-norm stack",
        parameter_count(model.encoder.norm)
    ))
    if model.config.stats_fusion:
        rows.append((
            f"stats path - mean/std/min/max x {model.config.input_features}"
            " + standardization buffers",
            "hand the head the order-free stats (the baseline's inputs)",
            0
        ))
    head_inputs = model.head[1].in_features
    rows.append((
        f"head - Dropout + Linear {head_inputs}→{model.config.class_count}",
        "pooled representation (+ stats) → activity logits",
        parameter_count(model.head)
    ))
    return rows


if __name__ == "__main__":
    torch.manual_seed(0)
    
    for config in (
        ModelConfig(),
        ModelConfig(stats_fusion=False),
        ModelConfig(input_features=4)
    ):
        example = torch.randn(8, WINDOW_SIZE, config.input_features)
        model = HARTransformer(config).eval()
        with torch.no_grad():
            logits = model(example)                  # Shape: [8, 6]
        assert logits.shape == (8, CLASS_COUNT), logits.shape
        assert torch.isfinite(logits).all(), "non-finite logits"
        print(
            f"stats_fusion={config.stats_fusion!s:<5} "
            f"input_features={config.input_features} forward OK "
            f"{tuple(example.shape)} -> {tuple(logits.shape)}  "
            f"parameters {count_parameters(model):,}"
        )

    model = HARTransformer()
    print(f"\nlayer audit (production config):\n{'component':<72} {'parameters':>10}")
    for component, _purpose, parameters in layer_audit(model):
        print(f"{component:<72} {parameters:>10,}")
    leaf_modules = sum(
        1 for module in model.modules() if not any(module.children())
    )
    print(f"{'TOTAL trainable':<72} {count_parameters(model):>10,}")
    print(
        f"leaf modules: {leaf_modules} | buffers: "
        f"{[name for name, _ in model.named_buffers()]} | "
        f"config: {model.config.to_dict()}"
    )

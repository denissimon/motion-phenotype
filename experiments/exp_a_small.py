"""Experiment A - capacity: model dimension 48, 2 layers, FFN 96.

Everything except the model size matches the shipped model, so the gap measures what the extra capacity buys.
"""
from experiments.common import run_experiment
from src.model import ModelConfig
from src.train import TrainConfig

if __name__ == "__main__":
    run_experiment(
        "exp_a_small",
        ModelConfig(
            model_dimension=48,
            attention_heads=4,
            encoder_layers=2,
            ffn_dimension=96,
            dropout=TrainConfig().dropout
        )
    )

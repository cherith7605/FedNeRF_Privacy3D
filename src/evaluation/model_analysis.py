"""
model_analysis.py

Analyzes the trained model.
"""

import platform
from pathlib import Path

import pandas as pd
import torch

from src.config import (
    RESULTS_PATH,
    CHECKPOINT_PATH,
)


class ModelAnalysis:

    def __init__(self, model):

        self.model = model

    # ---------------------------------------------------------

    def total_parameters(self):

        return sum(
            p.numel()
            for p in self.model.parameters()
        )

    # ---------------------------------------------------------

    def trainable_parameters(self):

        return sum(
            p.numel()
            for p in self.model.parameters()
            if p.requires_grad
        )

    # ---------------------------------------------------------

    def checkpoint_size(self):

        checkpoints = sorted(
            CHECKPOINT_PATH.glob("*.pth")
        )

        if not checkpoints:
            return 0.0

        latest = checkpoints[-1]

        size = latest.stat().st_size

        return round(size / (1024 * 1024), 2)

    # ---------------------------------------------------------

    def save(self):

        info = {

            "Total Parameters":
                self.total_parameters(),

            "Trainable Parameters":
                self.trainable_parameters(),

            "Checkpoint Size (MB)":
                self.checkpoint_size(),

            "PyTorch Version":
                torch.__version__,

            "Python Version":
                platform.python_version(),

            "Device":
                (
                    "CUDA"
                    if torch.cuda.is_available()
                    else "CPU"
                ),
        }

        df = pd.DataFrame(
            info.items(),
            columns=[
                "Metric",
                "Value",
            ],
        )

        df.to_csv(
            RESULTS_PATH / "model_analysis.csv",
            index=False,
        )

        with open(
            RESULTS_PATH / "model_analysis.txt",
            "w",
        ) as f:

            f.write(
                "FedNeRF-Privacy3D Model Analysis\n"
            )

            f.write("=" * 45 + "\n\n")

            for key, value in info.items():

                f.write(
                    f"{key}: {value}\n"
                )

        print("=" * 60)
        print("Model Analysis Generated Successfully")
        print(RESULTS_PATH)
        print("=" * 60)
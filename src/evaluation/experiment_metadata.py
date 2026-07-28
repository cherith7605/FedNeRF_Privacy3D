"""
experiment_metadata.py

Stores metadata for experiment reproducibility.
"""

import json
import platform
from datetime import datetime

import torch

from src.config import RESULTS_PATH


class ExperimentMetadata:

    def __init__(
        self,
        epochs,
        batch_size,
        learning_rate,
        optimizer="Adam",
        dataset="Synthetic-NeRF",
    ):

        self.metadata = {

            "project": "FedNeRF-Privacy3D",

            "timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "python_version": platform.python_version(),

            "torch_version": torch.__version__,

            "device": (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            ),

            "epochs": epochs,

            "batch_size": batch_size,

            "learning_rate": learning_rate,

            "optimizer": optimizer,

            "dataset": dataset,
        }

    # --------------------------------------------------------

    def save(self):

        output = RESULTS_PATH / "experiment_metadata.json"

        with open(output, "w") as f:

            json.dump(
                self.metadata,
                f,
                indent=4,
            )

        print("=" * 60)
        print("Experiment Metadata Saved")
        print(output)
        print("=" * 60)
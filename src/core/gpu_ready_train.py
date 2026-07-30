"""GPU-friendly training entry point for college GPU / CPU fallback."""

import os
import random
import time
from pathlib import Path

import torch

from src.config import PROJECT_ROOT
from src.core.train import train_model


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    # Lightweight configuration for college GPU and CPU fallback.
    epochs = 1
    batch_size = 128
    batches_per_image = 1
    max_batches = 10

    train_model(
        epochs=epochs,
        batch_size=batch_size,
        batches_per_image=batches_per_image,
        max_batches=max_batches,
    )

    print("\nGPU-ready training entry completed.")


if __name__ == "__main__":
    main()

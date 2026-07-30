"""GPU-friendly training entry point for college GPU / CPU fallback."""

import argparse
import os

import torch

from src.config import BATCH_SIZE, EPOCHS
from src.core.train import train_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train FedNeRF-Privacy3D with GPU/CPU fallback")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2048, help="Samples per batch")
    parser.add_argument(
        "--batches-per-image",
        type=int,
        default=8,
        help="How many batches to sample per image per epoch",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on total batches per epoch for quick smoke tests",
    )
    return parser.parse_args()


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    print(
        "Training configuration: "
        f"epochs={args.epochs}, batch_size={args.batch_size}, "
        f"batches_per_image={args.batches_per_image}, max_batches={args.max_batches}"
    )

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        batches_per_image=args.batches_per_image,
        max_batches=args.max_batches,
    )

    print("\nGPU-ready training entry completed.")


if __name__ == "__main__":
    main()

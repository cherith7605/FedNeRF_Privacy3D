"""
train.py

Main training loop for FedNeRF-Privacy3D.
"""

import random
import torch

from tqdm import tqdm

from src.data.dataset import BlenderDataset
from src.data.ray_batch_sampler import RayBatchSampler

from src.models.positional_encoding import PositionalEncoding
from src.models.tiny_nerf import TinyNeRF

from src.rendering.volume_rendering import VolumeRenderer

from src.core.trainer import Trainer
from src.core.checkpoint import CheckpointManager
from src.core.validate import validate_model

from src.utils.logger import Logger


def train_model(
    epochs=100,
    batch_size=2048,
    batches_per_image=4,
):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nUsing Device : {device.upper()}\n")

    dataset = BlenderDataset("train")

    sampler = RayBatchSampler(dataset)

    trainer = Trainer(
        model=TinyNeRF(),
        encoder=PositionalEncoding(),
        renderer=VolumeRenderer(),
        device=device,
    )

    checkpoint = CheckpointManager()

    logger = Logger()

    print("=" * 60)
    print("FedNeRF Local Training")
    print("=" * 60)

    for epoch in range(epochs):

        epoch_loss = 0.0
        epoch_psnr = 0.0
        total_batches = 0

        indices = list(range(len(dataset)))
        random.shuffle(indices)

        progress = tqdm(
            indices,
            desc=f"Epoch {epoch + 1}/{epochs}",
            leave=True,
        )

        for image_index in progress:

            # Train on multiple random ray batches from the same image
            for _ in range(batches_per_image):

                batch = sampler.sample_batch(
                    image_index=image_index,
                    batch_size=batch_size,
                )

                result = trainer.train_batch(
                    batch["origin"],
                    batch["direction"],
                    batch["rgb"],
                )

                epoch_loss += result["loss"]
                epoch_psnr += result["psnr"]
                total_batches += 1

                progress.set_postfix(
                    loss=f"{result['loss']:.4f}",
                    psnr=f"{result['psnr']:.2f}",
                )

        epoch_loss /= total_batches
        epoch_psnr /= total_batches

        validation = validate_model(
            trainer,
            batch_size=batch_size,
        )

        logger.log_train(
            epoch + 1,
            epoch_loss,
            epoch_psnr,
        )

        logger.log_validation(
            epoch + 1,
            validation["loss"],
            validation["psnr"],
        )

        print()
        print(f"Epoch {epoch + 1}/{epochs}")

        print(f"Train Loss      : {epoch_loss:.6f}")
        print(f"Train PSNR      : {epoch_psnr:.2f}")

        print(f"Validation Loss : {validation['loss']:.6f}")
        print(f"Validation PSNR : {validation['psnr']:.2f}")

        checkpoint.save(
            trainer.model,
            trainer.optimizer,
            epoch + 1,
            epoch_loss,
        )

    logger.close()

    print()
    print("Training Finished!")

    return trainer
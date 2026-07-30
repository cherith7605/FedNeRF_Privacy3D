"""
train.py

Improved Main Training Loop for FedNeRF-Privacy3D

Features
--------
- Training History CSV
- Best Model Saving
- Latest Checkpoint Saving
- Learning Rate Logging
- Cosine LR Scheduler
- Epoch Timing
- TensorBoard Logging
- Publication Ready

FedNeRF-Privacy3D
"""

import csv
import random
import time
from pathlib import Path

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
from src.evaluation.result_generator import ResultGenerator

from src.utils.logger import Logger


def train_model(
    epochs=100,
    batch_size=2048,
    batches_per_image=8,
    max_batches=None,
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
    from torch.optim.lr_scheduler import CosineAnnealingLR

    trainer.scheduler = CosineAnnealingLR(
        trainer.optimizer,
        T_max=epochs,
        eta_min=1e-6,
    )

    checkpoint = CheckpointManager()

    logger = Logger()

    results_dir = Path("outputs/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    result_generator = ResultGenerator()
    results_dir.mkdir(parents=True, exist_ok=True)

    history_csv = results_dir / "training_history.csv"

    with open(history_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Epoch",
            "Train Loss",
            "Train PSNR",
            "Validation Loss",
            "Validation PSNR",
            "Learning Rate",
            "Epoch Time (s)"
        ])

    best_psnr = -1.0

    print("=" * 60)
    print("FedNeRF Local Training")
    print("=" * 60)

    for epoch in range(epochs):

        start_time = time.time()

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

                if max_batches is not None and total_batches >= max_batches:
                    break

                progress.set_postfix(
                    loss=f"{result['loss']:.4f}",
                    psnr=f"{result['psnr']:.2f}",
                    lr=f"{result['lr']:.2e}",
                )

            if max_batches is not None and total_batches >= max_batches:
                break

        epoch_loss /= total_batches
        epoch_psnr /= total_batches

        validation = validate_model(
            trainer,
            batch_size=batch_size,
        )

        trainer.step_scheduler()

        current_lr = trainer.get_learning_rate()

        epoch_time = time.time() - start_time

        logger.log_train(
            epoch + 1,
            epoch_loss,
            epoch_psnr,
            learning_rate=current_lr,
            epoch_time=epoch_time,
        )

        logger.log_validation(
            epoch + 1,
            validation["loss"],
            validation["psnr"],
        )

        with open(history_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                epoch_loss,
                epoch_psnr,
                validation["loss"],
                validation["psnr"],
                current_lr,
                epoch_time,
            ])

        checkpoint.save(
            trainer.model,
            trainer.optimizer,
            epoch=epoch + 1,
            loss=validation["loss"],
            filename="best_model.pth",
            scheduler=trainer.scheduler,
            train_psnr=epoch_psnr,
            val_psnr=validation["psnr"],
            learning_rate=current_lr,
        )

        if validation["psnr"] > best_psnr:

            best_psnr = validation["psnr"]

            checkpoint.save(
                trainer.model,
                trainer.optimizer,
                epoch + 1,
                validation["loss"],
                filename="best_model.pth",
            )

        print()

        print(f"Epoch {epoch + 1}/{epochs}")

        print(f"Train Loss      : {epoch_loss:.6f}")
        print(f"Train PSNR      : {epoch_psnr:.2f}")

        print(f"Validation Loss : {validation['loss']:.6f}")
        print(f"Validation PSNR : {validation['psnr']:.2f}")

        print(f"Learning Rate   : {current_lr:.2e}")
        print(f"Epoch Time      : {epoch_time:.2f} sec")

    logger.close()

    print()
    print("=" * 60)
    print("Training Finished")
    print("=" * 60)
    print(f"Best Validation PSNR : {best_psnr:.2f} dB")
    print(f"Training History     : {history_csv}")
    print()

    evaluation_path = result_generator.evaluate_dataset()
    print(f"Evaluation Metrics   : {evaluation_path}")

    return trainer
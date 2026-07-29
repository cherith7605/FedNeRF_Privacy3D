"""
checkpoint.py

Checkpoint utilities for FedNeRF-Privacy3D.
"""

from pathlib import Path
import torch


class CheckpointManager:

    def __init__(self, checkpoint_dir="checkpoints"):

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        model,
        optimizer,
        epoch,
        loss,
        filename="latest.pth",
        scheduler=None,
        train_psnr=None,
        val_psnr=None,
        learning_rate=None,
    ):

        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }

        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()

        if train_psnr is not None:
            checkpoint["train_psnr"] = train_psnr

        if val_psnr is not None:
            checkpoint["val_psnr"] = val_psnr

        if learning_rate is not None:
            checkpoint["learning_rate"] = learning_rate

        path = self.checkpoint_dir / filename

        torch.save(checkpoint, path)

        return path

    def load(
        self,
        model,
        optimizer,
        filename="latest.pth",
    ):

        path = self.checkpoint_dir / filename

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        return checkpoint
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
            weights_only=False,
        )

        state_dict = checkpoint.get("model_state_dict", {})

        if not state_dict:
            raise RuntimeError(f"Checkpoint at {path} is missing model_state_dict")

        model_state = model.state_dict()
        filtered_state_dict = {}
        skipped = []

        for key, value in state_dict.items():
            if key not in model_state:
                skipped.append((key, "missing"))
                continue

            if model_state[key].shape != value.shape:
                skipped.append((key, f"shape:{tuple(value.shape)}->{tuple(model_state[key].shape)}"))
                continue

            filtered_state_dict[key] = value

        incompatible = model.load_state_dict(
            filtered_state_dict,
            strict=False,
        )

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(
                    checkpoint["optimizer_state_dict"]
                )
            except Exception:
                pass

        if skipped or incompatible.missing_keys or incompatible.unexpected_keys:
            print(
                "Checkpoint load warning: "
                f"skipped={skipped}, "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )

        return checkpoint
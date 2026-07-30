import torch.optim as optim

from src.models.tiny_nerf import TinyNeRF
from src.core.checkpoint import CheckpointManager


def test_checkpoint_roundtrip():
    model = TinyNeRF()

    optimizer = optim.Adam(
        model.parameters(),
        lr=5e-4,
    )

    manager = CheckpointManager(checkpoint_dir="temp_checkpoints")

    path = manager.save(
        model=model,
        optimizer=optimizer,
        epoch=5,
        loss=0.123,
    )

    checkpoint = manager.load(
        model,
        optimizer,
        filename=path.name,
    )

    assert checkpoint["epoch"] == 5
    assert checkpoint["loss"] == 0.123


if __name__ == "__main__":
    test_checkpoint_roundtrip()
    print("Checkpoint test passed")
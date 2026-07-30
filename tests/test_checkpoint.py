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


def test_checkpoint_load_skips_shape_mismatches():
    source_model = TinyNeRF(hidden_dim=256)
    target_model = TinyNeRF(hidden_dim=128)

    optimizer = optim.Adam(source_model.parameters(), lr=5e-4)
    manager = CheckpointManager(checkpoint_dir="temp_checkpoints")

    manager.save(
        model=source_model,
        optimizer=optimizer,
        epoch=3,
        loss=0.456,
        filename="shape_mismatch.pth",
    )

    checkpoint = manager.load(
        target_model,
        optimizer=None,
        filename="shape_mismatch.pth",
    )

    assert checkpoint["epoch"] == 3
    assert checkpoint["loss"] == 0.456


if __name__ == "__main__":
    test_checkpoint_roundtrip()
    test_checkpoint_load_skips_shape_mismatches()
    print("Checkpoint test passed")
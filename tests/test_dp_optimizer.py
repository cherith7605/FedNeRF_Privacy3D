"""Regression tests for the differential privacy optimizer."""

import torch

from src.models.tiny_nerf import TinyNeRF
from src.privacy.dp_optimizer import DPOptimizer


def test_dp_optimizer_runs():
    torch.manual_seed(0)
    model = TinyNeRF()
    optimizer = DPOptimizer(
        torch.optim.Adam(
            model.parameters(),
            lr=1e-3,
        )
    )

    loss = sum(parameter.mean() for parameter in model.parameters())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert optimizer.optimizer is not None
"""
dp_optimizer.py

Differential Privacy optimizer wrapper
for FedNeRF-Privacy3D.
"""

import torch
from src.config import (
    MAX_GRAD_NORM,
    NOISE_MULTIPLIER,
)


class DPOptimizer:
    """
    Implements Differential Privacy by

    1. Gradient clipping
    2. Gaussian noise addition
    """

    def __init__(
        self,
        optimizer,
        max_grad_norm=MAX_GRAD_NORM,
        noise_multiplier=NOISE_MULTIPLIER,
    ):

        self.optimizer = optimizer

        self.max_grad_norm = max_grad_norm

        self.noise_multiplier = noise_multiplier

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def zero_grad(self):

        self.optimizer.zero_grad()

    def step(self):

        parameters = []

        for group in self.optimizer.param_groups:

            for parameter in group["params"]:

                if parameter.grad is not None:

                    parameters.append(parameter)

        torch.nn.utils.clip_grad_norm_(
            parameters,
            self.max_grad_norm,
        )

        for parameter in parameters:

            noise = torch.normal(
                mean=0.0,
                std=self.noise_multiplier,
                size=parameter.grad.shape,
                device=parameter.grad.device,
            )

            parameter.grad += noise

        self.optimizer.step()

    def state_dict(self):
        """
        Returns optimizer state for checkpointing.
        """
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        """
        Restores optimizer state from a checkpoint.
        """
        self.optimizer.load_state_dict(state_dict)
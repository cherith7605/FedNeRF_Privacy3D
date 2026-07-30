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


class DPOptimizer(torch.optim.Optimizer):
    """Wraps an optimizer and adds gradient clipping plus Gaussian DP noise."""

    def __init__(
        self,
        optimizer,
        max_grad_norm=MAX_GRAD_NORM,
        noise_multiplier=NOISE_MULTIPLIER,
    ):
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("DPOptimizer requires a torch.optim.Optimizer instance")

        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier

        defaults = dict(optimizer.defaults)
        self.param_groups = optimizer.param_groups
        super().__init__(self.param_groups, defaults)

    @property
    def wrapped_param_groups(self):
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none=False):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        if closure is not None:
            loss = closure()
        else:
            loss = None

        parameters = []

        for group in self.optimizer.param_groups:

            for parameter in group["params"]:

                if parameter.grad is not None:

                    parameters.append(parameter)

        if not parameters:
            self.optimizer.step()
            return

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
        return loss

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
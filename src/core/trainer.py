"""
trainer.py

Improved Stable Generic NeRF Trainer

Improvements
------------
- Cosine Annealing LR Scheduler
- Weight Decay
- Gradient Clipping
- DP Optimizer Support
- FedProx Support
- Learning Rate Tracking
- Stable Training Pipeline

FedNeRF-Privacy3D
"""

import torch
import torch.optim as optim

from src.config import (
    MAX_GRAD_NORM,
    NOISE_MULTIPLIER,
    FEDERATED_ALGORITHM,
    FEDPROX_MU,
    ENABLE_DIFFERENTIAL_PRIVACY,
    ENABLE_HIERARCHICAL_SAMPLING,
    NUM_FINE_SAMPLES,
    LEARNING_RATE,
)

from src.data.sampler import RaySampler
from src.rendering.hierarchical_sampling import sample_pdf

from src.core.losses import (
    NeRFLoss,
    compute_psnr,
)


class Trainer:

    def __init__(
        self,
        model,
        encoder,
        renderer,
        learning_rate=LEARNING_RATE,
        device="cpu",
    ):

        self.device = device

        self.model = model.to(device)
        self.encoder = encoder.to(device)
        self.renderer = renderer.to(device)

        self.loss_fn = NeRFLoss()

        base_optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-6,
        )

        if ENABLE_DIFFERENTIAL_PRIVACY:

            from src.privacy.dp_optimizer import DPOptimizer

            self.optimizer = DPOptimizer(
                base_optimizer,
                max_grad_norm=MAX_GRAD_NORM,
                noise_multiplier=NOISE_MULTIPLIER,
            )

            print("\nDifferential Privacy : ENABLED")
            print(f"Noise Multiplier     : {NOISE_MULTIPLIER}")
            print(f"Max Grad Norm        : {MAX_GRAD_NORM}")

        else:

            self.optimizer = base_optimizer

            print("\nDifferential Privacy : DISABLED")
            print("Using Standard Adam Optimizer")

        self.scheduler = None

        self.ray_sampler = RaySampler()

        self.set_global_parameters()

    def set_global_parameters(self):

        self.global_parameters = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

    def fedprox_loss(self):

        if FEDERATED_ALGORITHM.lower() != "fedprox":
            return 0.0

        proximal_term = 0.0

        for parameter, global_parameter in zip(
            self.model.parameters(),
            self.global_parameters,
        ):
            proximal_term += (
                parameter - global_parameter
            ).pow(2).sum()

        return (FEDPROX_MU / 2.0) * proximal_term

    def get_learning_rate(self):

        return self.optimizer.param_groups[0]["lr"]

    def step_scheduler(self):
    
        if self.scheduler is not None:
            self.scheduler.step()

    def train_batch(
        self,
        ray_origins,
        ray_directions,
        target_rgb,
    ):

        self.model.train()

        ray_origins = ray_origins.to(self.device)
        ray_directions = ray_directions.to(self.device)
        target_rgb = target_rgb.to(self.device)

        points, depth = self.ray_sampler.sample_points(
            ray_origins,
            ray_directions,
            perturb=True,
        )

        batch_size = points.shape[0]
        num_samples = points.shape[1]

        encoded = self.encoder(
            points.reshape(-1, 3)
        )

        rgb, density = self.model(encoded)

        rgb = rgb.reshape(
            batch_size,
            num_samples,
            3,
        )

        density = density.reshape(
            batch_size,
            num_samples,
            1,
        )

        prediction, _, _, _ = self.renderer(
            rgb,
            density,
            depth,
        )

        prediction = torch.clamp(
            prediction,
            0.0,
            1.0,
        )

        if torch.isnan(prediction).any():
            raise RuntimeError(
                "NaN detected in renderer output."
            )

        if torch.isinf(prediction).any():
            raise RuntimeError(
                "Inf detected in renderer output."
            )

        loss = self.loss_fn(
            prediction,
            target_rgb,
        )

        loss = loss + self.fedprox_loss()

        if torch.isnan(loss):
            raise RuntimeError(
                "Loss became NaN."
            )

        if torch.isinf(loss):
            raise RuntimeError(
                "Loss became Inf."
            )

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=1.0,
        )

        self.optimizer.step()

        return {
            "loss": loss.item(),
            "psnr": compute_psnr(loss),
            "lr": self.get_learning_rate(),
        }
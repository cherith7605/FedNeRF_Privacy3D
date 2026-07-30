"""
sampler.py

Ray sampling for NeRF.
"""

import torch


class RaySampler:

    def __init__(
        self,
        near=2.0,
        far=6.0,
        num_samples=64,
    ):
        self.near = near
        self.far = far
        self.num_samples = num_samples

    def sample_points(
        self,
        ray_origins: torch.Tensor,
        ray_directions: torch.Tensor,
        perturb: bool = False,
    ):

        t_values = torch.linspace(
            self.near,
            self.far,
            self.num_samples,
            device=ray_origins.device,
        )

        if perturb:

            mids = 0.5 * (t_values[:-1] + t_values[1:])

            lower = torch.cat(
                [t_values[:1], mids],
                dim=0,
            )

            upper = torch.cat(
                [mids, t_values[-1:]],
                dim=0,
            )

            t_rand = torch.rand_like(t_values)

            t_values = lower + (upper - lower) * t_rand

        # Full image: (H, W, 3)
        if ray_origins.dim() == 3:

            sample_points = (
                ray_origins[..., None, :]
                + ray_directions[..., None, :]
                * t_values.view(1, 1, -1, 1)
            )

        # Ray batch: (N, 3)
        elif ray_origins.dim() == 2:

            sample_points = (
                ray_origins[:, None, :]
                + ray_directions[:, None, :]
                * t_values.view(1, -1, 1)
            )

        else:
            raise ValueError(
                f"Unsupported ray shape: {ray_origins.shape}"
            )

        return sample_points, t_values
    def compute_points(
        self,
        ray_origins: torch.Tensor,
        ray_directions: torch.Tensor,
        depth_values: torch.Tensor,
    ):
        """
        Compute 3D sample points from ray origins, ray directions,
        and arbitrary depth values.

        Parameters
        ----------
        ray_origins : (N, 3) or (H, W, 3)

        ray_directions : (N, 3) or (H, W, 3)

        depth_values : (N, S) or (S,)

        Returns
        -------
        sample_points
        """

        if ray_origins.dim() == 3:

            sample_points = (
                ray_origins[..., None, :]
                + ray_directions[..., None, :]
                * depth_values[..., :, None]
            )

        elif ray_origins.dim() == 2:

            if depth_values.dim() == 1:
                depth_values = depth_values.unsqueeze(0).expand(
                    ray_origins.shape[0],
                    -1,
                )

            sample_points = (
                ray_origins[:, None, :]
                + ray_directions[:, None, :]
                * depth_values[..., None]
            )

        else:
            raise ValueError(
                f"Unsupported ray shape: {ray_origins.shape}"
            )

        return sample_points
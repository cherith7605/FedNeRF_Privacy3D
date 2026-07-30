"""
hierarchical_sampling.py

Hierarchical Importance Sampling for NeRF.

FedNeRF-Privacy3D
"""

import torch


def sample_pdf(
    depth_values: torch.Tensor,
    weights: torch.Tensor,
    num_samples: int,
    deterministic: bool = False,
):
    """
    Hierarchical Importance Sampling using inverse transform sampling.

    Parameters
    ----------
    depth_values
        Coarse depth samples.
        Shape:
            (N,) or (B, N)

    weights
        Rendering weights from the coarse pass.
        Shape:
            (B, N)

    num_samples
        Number of fine samples.

    deterministic
        If True, uses uniformly spaced samples.
        Otherwise random samples.

    Returns
    -------
    torch.Tensor

        Fine depth samples.

        Shape:
            (B, num_samples)
    """

    if depth_values.dim() == 1:
        depth_values = depth_values.unsqueeze(0).expand(
            weights.shape[0],
            -1,
        )

    # Prevent zero-probability bins
    weights = weights + 1e-5

    pdf = weights / torch.sum(
        weights,
        dim=-1,
        keepdim=True,
    )

    cdf = torch.cumsum(
        pdf,
        dim=-1,
    )

    cdf = torch.cat(
        [
            torch.zeros_like(cdf[..., :1]),
            cdf,
        ],
        dim=-1,
    )

    if deterministic:

        u = torch.linspace(
            0.0,
            1.0,
            num_samples,
            device=weights.device,
        )

        u = u.expand(
            weights.shape[0],
            num_samples,
        )

    else:

        u = torch.rand(
            weights.shape[0],
            num_samples,
            device=weights.device,
        )

    inds = torch.searchsorted(
        cdf,
        u,
        right=True,
    )

    below = torch.clamp(
        inds - 1,
        min=0,
    )

    above = torch.clamp(
        inds,
        max=cdf.shape[-1] - 1,
    )

    cdf_g = torch.stack(
        [
            torch.gather(cdf, 1, below),
            torch.gather(cdf, 1, above),
        ],
        dim=-1,
    )

    depth_pad = torch.cat(
        [
            depth_values,
            depth_values[..., -1:],
        ],
        dim=-1,
    )

    depth_g = torch.stack(
        [
            torch.gather(depth_pad, 1, below),
            torch.gather(depth_pad, 1, above),
        ],
        dim=-1,
    )

    denom = cdf_g[..., 1] - cdf_g[..., 0]

    denom = torch.where(
        denom < 1e-5,
        torch.ones_like(denom),
        denom,
    )

    t = (u - cdf_g[..., 0]) / denom

    samples = depth_g[..., 0] + t * (
        depth_g[..., 1] - depth_g[..., 0]
    )

    return samples
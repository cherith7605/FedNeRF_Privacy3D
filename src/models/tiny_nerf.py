"""
tiny_nerf.py

Tiny-NeRF Network
FedNeRF-Privacy3D

Research Version V2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyNeRF(nn.Module):
    """
    Tiny-NeRF MLP

    Input:
        Positional Encoding (63)

    Output:
        RGB (3)
        Density (1)
    """

    def __init__(
        self,
        input_dim=63,
        hidden_dim=256,
    ):
        super().__init__()

        # First Feature Extraction Block
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Skip Connection Block
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Density Head
        self.density_head = nn.Linear(hidden_dim, 1)

        # RGB Head
        self.rgb_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid(),
        )

        self.initialize_weights()

    def initialize_weights(self):
        """
        Xavier initialization for stable training.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):

        features1 = self.block1(x)

        features2 = torch.cat(
            [features1, x],
            dim=-1,
        )

        features = self.block2(features2)

        density = F.softplus(
            self.density_head(features)
        )

        rgb = self.rgb_head(features)

        return rgb, density
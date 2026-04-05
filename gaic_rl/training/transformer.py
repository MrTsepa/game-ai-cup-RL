"""Transformer-based feature extractor for set-structured observations.

Treats asteroids, friendly ships, and opponent ships as entity tokens.
Uses self-attention to learn which entities matter for the current decision.
"""

import torch
import torch.nn as nn
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Observation layout for enriched 3-ship obs (212 dim):
# [0:2]     global: tick, score_diff
# [2:6]     my_ship: x, y, vx, vy
# [6:14]    friendly ships: 2 × (x, y, vx, vy)
# [14:26]   opponent ships: 3 × (x, y, vx, vy)
# [26:146]  asteroids: 20 × (exists, x, y, vx, vy, size)
# [146:206] enriched: 20 × (am_closest, dist_to_base, baseward_speed)
# [206:212] aggregates: 6 global features

GLOBAL_DIM = 2 + 4 + 6  # tick, score_diff, my_ship(4), aggregates(6)
SHIP_DIM = 4             # x, y, vx, vy
N_FRIENDLY = 2
N_OPPONENT = 3
ASTEROID_DIM = 9         # exists, x, y, vx, vy, size, am_closest, dist_to_base, baseward_speed
N_ASTEROIDS = 20


class EntityEmbedding(nn.Module):
    """Embed different entity types into a common dimension."""

    def __init__(self, embed_dim):
        super().__init__()
        self.global_embed = nn.Linear(GLOBAL_DIM, embed_dim)
        self.ship_embed = nn.Linear(SHIP_DIM, embed_dim)
        self.asteroid_embed = nn.Linear(ASTEROID_DIM, embed_dim)

        # Learnable type embeddings
        self.type_embed = nn.Embedding(4, embed_dim)  # global, friendly, opponent, asteroid

    def forward(self, obs):
        """Parse flat obs into entity tokens.

        Returns: (tokens, mask) where mask is True for valid tokens.
        """
        batch = obs.shape[0]
        device = obs.device
        tokens = []
        masks = []

        # Global token (always valid)
        global_feats = torch.cat([obs[:, 0:6], obs[:, 206:212]], dim=1)  # tick, score, my_ship, aggregates
        global_tok = self.global_embed(global_feats) + self.type_embed(torch.zeros(batch, dtype=torch.long, device=device))
        tokens.append(global_tok.unsqueeze(1))
        masks.append(torch.ones(batch, 1, dtype=torch.bool, device=device))

        # Friendly ship tokens
        for i in range(N_FRIENDLY):
            start = 6 + i * SHIP_DIM
            ship_feats = obs[:, start:start + SHIP_DIM]
            ship_tok = self.ship_embed(ship_feats) + self.type_embed(torch.ones(batch, dtype=torch.long, device=device))
            tokens.append(ship_tok.unsqueeze(1))
            # Valid if not all zeros
            valid = ship_feats.abs().sum(dim=1) > 0
            masks.append(valid.unsqueeze(1))

        # Opponent ship tokens
        for i in range(N_OPPONENT):
            start = 14 + i * SHIP_DIM
            ship_feats = obs[:, start:start + SHIP_DIM]
            ship_tok = self.ship_embed(ship_feats) + self.type_embed(2 * torch.ones(batch, dtype=torch.long, device=device))
            tokens.append(ship_tok.unsqueeze(1))
            valid = ship_feats.abs().sum(dim=1) > 0
            masks.append(valid.unsqueeze(1))

        # Asteroid tokens
        for i in range(N_ASTEROIDS):
            base_start = 26 + i * 6
            enriched_start = 146 + i * 3
            # Combine base (6) + enriched (3) = 9 features
            ast_feats = torch.cat([
                obs[:, base_start:base_start + 6],
                obs[:, enriched_start:enriched_start + 3],
            ], dim=1)
            ast_tok = self.asteroid_embed(ast_feats) + self.type_embed(3 * torch.ones(batch, dtype=torch.long, device=device))
            tokens.append(ast_tok.unsqueeze(1))
            # Valid if exists flag > 0
            valid = obs[:, base_start] > 0.5
            masks.append(valid.unsqueeze(1))

        tokens = torch.cat(tokens, dim=1)  # (batch, n_tokens, embed_dim)
        mask = torch.cat(masks, dim=1)      # (batch, n_tokens)
        return tokens, mask


class TransformerFeatureExtractor(BaseFeaturesExtractor):
    """Transformer-based feature extractor for SB3.

    Parses the flat observation into entity tokens, runs self-attention,
    and outputs a fixed-size feature vector from the CLS token.
    """

    def __init__(self, observation_space: spaces.Box, embed_dim=128, n_heads=4,
                 n_layers=2, features_dim=128):
        super().__init__(observation_space, features_dim)

        self.entity_embed = EntityEmbedding(embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.output_proj = nn.Linear(embed_dim, features_dim)

    def forward(self, obs):
        tokens, mask = self.entity_embed(obs)

        # Zero out invalid tokens instead of using padding mask
        # (MPS doesn't support nested tensor ops needed for mask)
        tokens = tokens * mask.unsqueeze(-1).float()

        tokens = self.transformer(tokens)

        # Use CLS token (index 0 = global token) as output
        cls_output = tokens[:, 0]
        return self.output_proj(cls_output)

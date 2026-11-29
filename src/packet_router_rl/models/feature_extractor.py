"""Custom policy network: a weight-sharing feature extractor for the Dict observation.

Every link of the network follows the same rules, and so does every router
and every server, so one small encoder is learned per type of element and
applied to all its copies (weight sharing, as in a graph or set network). A
learned identity embedding is added to each copy, because copies still play
different roles (R5 has no quarantine output, S1 is the fastest server...).

    links   (2, 17, 4) -> shared link encoder: Conv1d over the 4 cells   -> 17 x 32 -> Linear 256
    routers (6, 8)     -> shared router MLP 8 + id -> 32                  -> 6 x 32  = 192
    servers (4, 5)     -> shared server MLP 5 + id -> 16                  -> 4 x 16  = 64
    global  (13,)      -> Linear 32                                       -> 32
    concat (544) -> Linear 256 -> ReLU  = features; MaskablePPO adds the policy
    head (128 -> 21 logits) and the value head (128 -> 1) on top.

The cell axis is convolved, not flattened, so the encoder sees how close a
packet is to the router at the end of the link wherever the link is.
"""

from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class SharedElementEncoder(nn.Module):
    """One MLP applied to every element of a set, plus a learned identity embedding."""

    def __init__(self, n_elements: int, in_features: int, out_features: int, id_dim: int = 4) -> None:
        super().__init__()
        self.identity = nn.Embedding(n_elements, id_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_features + id_dim, out_features),
            nn.ReLU(),
            nn.Linear(out_features, out_features),
            nn.ReLU(),
        )
        self.register_buffer("ids", torch.arange(n_elements), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, n, f) -> (B, n * out)
        ids = self.identity(self.ids).unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.mlp(torch.cat([x, ids], dim=-1)).flatten(1)


class LinkEncoder(nn.Module):
    """Conv1d over the cells of one link, shared by every link."""

    def __init__(self, n_links: int, channels: int, cells: int, out_features: int = 32, id_dim: int = 8) -> None:
        super().__init__()
        self.n_links = n_links
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=2),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        conv_out = 16 * (cells - 2)
        self.identity = nn.Embedding(n_links, id_dim)
        self.out = nn.Sequential(nn.Linear(conv_out + id_dim, out_features), nn.ReLU())
        self.register_buffer("ids", torch.arange(n_links), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, L, cells) -> (B, L * out)
        b, c, n, cells = x.shape
        per_link = x.permute(0, 2, 1, 3).reshape(b * n, c, cells)  # every link through the same conv
        h = self.conv(per_link).reshape(b, n, -1)
        ids = self.identity(self.ids).unsqueeze(0).expand(b, -1, -1)
        return self.out(torch.cat([h, ids], dim=-1)).flatten(1)


class RouterNetExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        channels, n_links, cells = observation_space["links"].shape
        n_routers, router_features = observation_space["routers"].shape
        n_servers, server_features = observation_space["servers"].shape
        (global_features,) = observation_space["global"].shape

        self.links = LinkEncoder(n_links, channels, cells, out_features=32)
        self.links_out = nn.Sequential(nn.Linear(n_links * 32, 256), nn.ReLU())
        self.routers = SharedElementEncoder(n_routers, router_features, 32)
        self.servers = SharedElementEncoder(n_servers, server_features, 16)
        self.globals = nn.Sequential(nn.Linear(global_features, 32), nn.ReLU())
        concat = 256 + n_routers * 32 + n_servers * 16 + 32
        self.trunk = nn.Sequential(nn.Linear(concat, features_dim), nn.ReLU())

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [
            self.links_out(self.links(obs["links"])),
            self.routers(obs["routers"]),
            self.servers(obs["servers"]),
            self.globals(obs["global"]),
        ]
        return self.trunk(torch.cat(parts, dim=1))


def policy_kwargs(features_dim: int = 256) -> dict:
    """``policy_kwargs`` for MaskablePPO("MultiInputPolicy", ...)."""
    return {
        "features_extractor_class": RouterNetExtractor,
        "features_extractor_kwargs": {"features_dim": features_dim},
        "net_arch": {"pi": [128], "vf": [128]},
    }

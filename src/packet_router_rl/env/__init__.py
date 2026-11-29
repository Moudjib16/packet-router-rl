"""Gymnasium environment for Packet Router: Cyber Defense."""

import gymnasium as gym

from .router_env import RouterEnv

ENV_ID = "PacketRouter-v0"

if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="packet_router_rl.env.router_env:RouterEnv")

__all__ = ["ENV_ID", "RouterEnv"]

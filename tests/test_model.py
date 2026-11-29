"""The custom weight-sharing network."""

import numpy as np
import torch

from packet_router_rl.env import RouterEnv
from packet_router_rl.models import RouterNetExtractor, policy_kwargs


def _batch(env, n=5):
    obs = [env.reset(seed=s)[0] for s in range(n)]
    return {k: torch.as_tensor(np.stack([o[k] for o in obs])) for k in obs[0]}


def test_extractor_outputs_the_feature_size():
    env = RouterEnv()
    net = RouterNetExtractor(env.observation_space, features_dim=256)
    out = net(_batch(env))
    assert out.shape == (5, 256) and torch.isfinite(out).all()


def test_links_share_one_encoder():
    env = RouterEnv()
    net = RouterNetExtractor(env.observation_space)
    # Swapping the contents of two links changes only their own slots of the encoding.
    x = _batch(env, 1)["links"].clone()
    x[0, :, 3] = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=x.dtype)
    enc = net.links(x).reshape(1, 17, -1)
    y = x.clone()
    y[0, :, 3], y[0, :, 5] = x[0, :, 5], x[0, :, 3]
    enc_y = net.links(y).reshape(1, 17, -1)
    assert torch.allclose(enc[0, 0], enc_y[0, 0])  # an untouched link is unchanged
    n_params = sum(p.numel() for p in net.links.conv.parameters())
    assert n_params < 1000  # one small encoder, not one per link


def test_maskable_ppo_builds_with_the_custom_network():
    from sb3_contrib import MaskablePPO

    model = MaskablePPO("MultiInputPolicy", RouterEnv(), policy_kwargs=policy_kwargs(), n_steps=64, batch_size=32, verbose=0)
    assert isinstance(model.policy.features_extractor, RouterNetExtractor)
    model.learn(128)

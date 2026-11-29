"""The Gymnasium environment: API compliance, masks, reward and parity with the game."""

import os

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from packet_router_rl.env import RouterEnv
from packet_router_rl.game import N_ACTIONS, NOOP, Game, GameConfig, apply_index, valid_actions


def _random_episode(env, seed, max_steps=None):
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    total, steps = 0.0, 0
    while True:
        mask = env.action_masks()
        action = int(rng.choice(np.flatnonzero(mask)))
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        total += reward
        steps += 1
        if terminated or truncated or (max_steps and steps >= max_steps):
            return total, steps, info


def test_passes_the_gymnasium_checker():
    env = RouterEnv()
    check_env(env, skip_render_check=True)
    assert env.action_space.n == N_ACTIONS == 21


def test_masks_match_the_game_and_noop_is_always_allowed():
    env = RouterEnv()
    env.reset(seed=0)
    mask = env.action_masks()
    assert mask.dtype == bool and mask.shape == (N_ACTIONS,) and mask[NOOP]
    assert list(mask) == valid_actions(env.game)


def test_reward_is_score_change_plus_end_bonus():
    env = RouterEnv(score_scale=5.0, win_bonus=10.0, loss_penalty=10.0)
    total, steps, info = _random_episode(env, seed=3)
    end = 10.0 if info["won"] else -10.0
    assert total == pytest.approx(info["score"] / 5.0 + end)
    assert steps <= (env.config.total_ticks + env.config.final_flush_ticks) // 2 + 1


def test_integrity_penalty_is_added_per_point_lost():
    plain = RouterEnv()
    shaped = RouterEnv(integrity_penalty=2.0)
    t1, _, info1 = _random_episode(plain, seed=4)
    t2, _, info2 = _random_episode(shaped, seed=4)
    assert info1["score"] == info2["score"]
    assert t2 == pytest.approx(t1 - 2.0 * (plain.config.integrity - info2["integrity"]))


def test_seeds_training_games_away_from_the_evaluation_seeds_and_replays_exactly():
    env = RouterEnv()
    _, info = env.reset(seed=1)
    assert info["game_seed"] >= 10_000
    _, info = env.reset(options={"game_seed": 7})
    assert info["game_seed"] == 7
    a = _random_episode(RouterEnv(), seed=11, max_steps=300)
    b = _random_episode(RouterEnv(), seed=11, max_steps=300)
    assert a == b


def test_same_actions_give_the_same_game_as_human_play():
    """The agent and a human (play.py) go through the same engine calls."""
    env = RouterEnv()
    env.reset(options={"game_seed": 5})
    game = Game(GameConfig(), seed=5)
    rng = np.random.default_rng(0)
    while not game.done:
        action = int(rng.choice(np.flatnonzero(valid_actions(game))))
        apply_index(game, action)
        game.step()
        game.step()
        env.step(action)
        assert env.game.score == game.score and env.game.integrity == game.integrity
    assert env.game.done


def test_curriculum_start_wave():
    env = RouterEnv(start_wave=2)
    obs, info = env.reset(seed=0)
    assert info["wave"] == 3
    _, info = env.reset(options={"start_wave": 0})
    assert info["wave"] == 1


def test_rgb_array_render():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    env = RouterEnv(render_mode="rgb_array")
    env.reset(seed=0)
    env.step(NOOP)
    frame = env.render()
    assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8 and frame.max() > 0
    env.close()

"""Play many games per agent through the environment and turn them into tables.

Agents share one interface, ``agent.act(env) -> action index``:

    RLAgent      the trained MaskablePPO model (deterministic, with action masks)
    RuleAgent    the rule-based baseline (agents/rule_based.py)
    RandomAgent  a uniformly random valid action (a floor for every metric)

Each game gives one row of metrics (see ``METRICS``); ``summarize`` turns the
rows into one line per agent and ``compare`` runs the Mann-Whitney U test.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import RuleBasedAgent
from ..env import RouterEnv
from ..game import EventKind, Outcome, PacketKind

# Why each metric (for the report):
METRICS = {
    "score": "main objective: the game score",
    "total_reward": "the quantity the RL agent was trained to maximise",
    "won": "beats the game (survives all waves with integrity left)",
    "waves_survived": "how far the agent gets, informative even when it loses",
    "integrity_left": "how much damage got through",
    "delivery_rate": "load balancing: valid packets delivered / valid packets spawned",
    "red_block_rate": "defence: red packets quarantined or purged / red packets resolved",
    "red_leaked": "defence failures (leaks cost integrity)",
    "crashes": "overheat twist: server crashes per game",
    "purges": "thermal twist: how often the firewall is used",
    "hot_ratio": "thermal twist: share of router time spent hot (sampled at each decision)",
    "actions_per_s": "how busy the agent is (game seconds), compared with its 5-per-second budget",
    "ms_per_step": "computation cost of one decision",
    "lost_w1": "integrity lost in wave 1 (lost_w1 ... lost_w10: where in the game the damage happens)",
}


class RandomAgent:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: RouterEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class RuleAgent:
    name = "rule"

    def __init__(self) -> None:
        self.agent = RuleBasedAgent()

    def act(self, env: RouterEnv) -> int:
        return self.agent.act(env.game)


class RLAgent:
    name = "rl"

    def __init__(self, model_path: str | Path) -> None:
        import torch
        from sb3_contrib import MaskablePPO

        torch.set_num_threads(1)
        self.model = MaskablePPO.load(str(model_path), device="cpu")

    def act(self, env: RouterEnv) -> int:
        """Uses ``env.last_obs``, the observation ``play_game`` stores after each step."""
        action, _ = self.model.predict(env.last_obs, action_masks=env.action_masks(), deterministic=True)
        return int(action)


def make_agent(name: str, model_path: str | Path | None = None, seed: int = 0):
    if name == "rl":
        if model_path is None:
            raise ValueError("the RL agent needs a model path")
        return RLAgent(model_path)
    if name == "rule":
        return RuleAgent()
    if name == "random":
        return RandomAgent(seed)
    raise ValueError(f"unknown agent {name!r}")


def play_game(env: RouterEnv, agent, seed: int) -> dict:
    """Play traffic seed ``seed`` to the end and return its metrics."""
    obs, _ = env.reset(options={"game_seed": seed})
    env.last_obs = obs
    total_reward, steps, act_time, hot, acting = 0.0, 0, 0.0, 0, 0
    lost = [0] * env.game.config.n_waves  # integrity lost per wave
    done = False
    while not done:
        t0 = time.perf_counter()
        action = agent.act(env)
        act_time += time.perf_counter() - t0
        acting += action != 0
        wave, integrity = env.game.wave, env.game.integrity  # a decision never spans two waves
        obs, reward, done, _, info = env.step(action)
        lost[wave] += integrity - env.game.integrity
        env.last_obs = obs
        total_reward += reward
        steps += 1
        hot += sum(env.game.is_hot(r) for r in range(len(env.game.routers)))
    game = env.game
    c = game.counts
    valid = game.spawned[PacketKind.NORMAL]
    blocked = c[EventKind.QUARANTINED] + c[EventKind.PURGED]
    resolved = blocked + c[EventKind.LEAKED]
    won = game.outcome is Outcome.WON
    return {
        "agent": agent.name,
        "seed": seed,
        "score": game.score,
        "total_reward": round(total_reward, 4),
        "won": int(won),
        "waves_survived": game.config.n_waves if won else game.wave,
        "integrity_left": game.integrity,
        "delivered": c[EventKind.DELIVERED],
        "delivery_rate": round(c[EventKind.DELIVERED] / valid, 4) if valid else 0.0,
        "red_blocked": blocked,
        "red_leaked": c[EventKind.LEAKED],
        "red_block_rate": round(blocked / resolved, 4) if resolved else 0.0,
        "crashes": c[EventKind.SERVER_CRASH],
        "purges": c[EventKind.PURGE],
        "hot_ratio": round(hot / (6 * steps), 4) if steps else 0.0,
        "steps": steps,
        "actions_per_s": round(acting / (game.tick * game.config.tick_seconds), 3) if game.tick else 0.0,
        "ms_per_step": round(1000 * act_time / steps, 4) if steps else 0.0,
        **{f"lost_w{w + 1}": n for w, n in enumerate(lost)},
    }


_WORKER: dict = {}


def _init_worker(name: str, model_path: str | None) -> None:
    _WORKER["env"] = RouterEnv()
    _WORKER["agent"] = make_agent(name, model_path)


def _play_seed(seed: int) -> dict:
    return play_game(_WORKER["env"], _WORKER["agent"], seed)


def evaluate(name: str, seeds, model_path: str | Path | None = None, workers: int = 8) -> pd.DataFrame:
    """One row per game of agent ``name`` on ``seeds``, played in ``workers`` processes."""
    seeds = list(seeds)
    path = None if model_path is None else str(model_path)
    if workers <= 1:
        _init_worker(name, path)
        rows = [_play_seed(s) for s in seeds]
    else:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(name, path)) as pool:
            rows = list(pool.map(_play_seed, seeds, chunksize=4))
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per agent: mean of every metric, plus spread and win rate."""
    g = rows.groupby("agent", sort=False)
    out = pd.DataFrame(
        {
            "games": g.size(),
            "score_mean": g["score"].mean(),
            "score_std": g["score"].std(),
            "score_median": g["score"].median(),
            "score_max": g["score"].max(),
            "win_rate": g["won"].mean(),
            "waves_survived_mean": g["waves_survived"].mean(),
        }
    )
    for metric in ("total_reward", "integrity_left", "delivery_rate", "red_block_rate", "red_leaked", "crashes", "purges", "hot_ratio", "actions_per_s", "ms_per_step"):
        if metric in rows:
            out[f"{metric}_mean"] = g[metric].mean()
    return out.round(4).reset_index()


def compare(rows: pd.DataFrame, a: str, b: str, metric: str = "score") -> dict:
    """Two-sided Mann-Whitney U test of ``metric`` between agents ``a`` and ``b``,
    with the rank-biserial correlation as effect size (+1: ``a`` always higher)."""
    from scipy.stats import mannwhitneyu

    x = rows.loc[rows["agent"] == a, metric]
    y = rows.loc[rows["agent"] == b, metric]
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    return {
        "metric": metric,
        "agent_a": a,
        "agent_b": b,
        "median_a": float(x.median()),
        "median_b": float(y.median()),
        "u_statistic": float(u),
        "p_value": float(p),
        "rank_biserial": float(2 * u / (len(x) * len(y)) - 1),
    }

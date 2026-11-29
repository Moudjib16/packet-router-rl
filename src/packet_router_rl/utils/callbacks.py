"""Training callbacks: per-episode logging for the convergence analysis.

SB3 already logs ``rollout/ep_rew_mean`` (a mean over the last 100 episodes,
at each update). The assignment asks for the total (undiscounted) reward of
every episode, so this callback writes one point per finished episode to
TensorBoard, under ``episode/``, with a rolling mean over ``window`` episodes,
and the same rows to ``episodes.csv`` for the notebook.

With ``resume=True`` (``train.py --resume``) the CSV is appended to and the
episode count and rolling window carry on from its last rows, so a run that
is continued keeps one unbroken learning curve.
"""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from torch.utils.tensorboard import SummaryWriter

EPISODE_FIELDS = ("episode", "timesteps", "total_reward", "rolling_mean", "score", "wave", "won", "crashes", "purges", "leaked", "game_seed")


class EpisodeLogger(BaseCallback):
    def __init__(self, log_dir: Path, window: int = 100, resume: bool = False, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_dir = Path(log_dir)
        self.window = window
        self.resume = resume
        self._recent: deque[float] = deque(maxlen=window)
        self._episodes = 0
        self._writer: SummaryWriter | None = None
        self._csv = None
        self._rows = None

    def _on_training_start(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / "episodes.csv"
        append = self.resume and path.exists() and path.stat().st_size > 0
        if append:
            with path.open(newline="", encoding="utf-8") as f:
                previous = list(csv.DictReader(f))
            self._episodes = int(previous[-1]["episode"]) if previous else 0
            self._recent.extend(float(r["total_reward"]) for r in previous[-self.window:])
        self._writer = SummaryWriter(str(self.log_dir / "episodes"))
        self._csv = path.open("a" if append else "w", newline="", encoding="utf-8")
        self._rows = csv.DictWriter(self._csv, fieldnames=EPISODE_FIELDS)
        if not append:
            self._rows.writeheader()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")  # added by Monitor when a game ends
            if episode is None:
                continue
            self._episodes += 1
            total = float(episode["r"])
            self._recent.append(total)
            row = {
                "episode": self._episodes,
                "timesteps": self.num_timesteps,
                "total_reward": total,
                "rolling_mean": float(np.mean(self._recent)),
                "score": info.get("score"),
                "wave": info.get("wave"),
                "won": int(bool(info.get("won"))),
                "crashes": info.get("crashes"),
                "purges": info.get("purges"),
                "leaked": info.get("leaked"),
                "game_seed": info.get("game_seed"),
            }
            self._rows.writerow(row)
            w, n = self._writer, self._episodes
            w.add_scalar("episode/total_reward", total, n)
            w.add_scalar(f"episode/total_reward_rolling_mean_{self.window}", row["rolling_mean"], n)
            w.add_scalar("episode/total_reward_by_timestep", total, self.num_timesteps)
            for key in ("score", "wave", "won", "crashes", "purges", "leaked"):
                w.add_scalar(f"episode/{key}", float(row[key] or 0), n)
        return True

    def _on_rollout_end(self) -> None:
        if self._csv is not None:
            self._csv.flush()
        if self._writer is not None:
            self._writer.flush()

    def _on_training_end(self) -> None:
        if self._csv is not None:
            self._csv.close()
        if self._writer is not None:
            self._writer.close()

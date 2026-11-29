"""Train the RL agent: MaskablePPO with the custom weight-sharing network.

    uv run train.py                               # 10M steps, 8 parallel games
    uv run train.py --timesteps 2000000 --run smoke
    uv run train.py --integrity-penalty 2         # reward shaping variant
    uv run train.py --run final --resume models/final/final_model.zip --timesteps 5000000
                                                  # continue a run (logs are extended, not restarted)

Outputs
    logs/tensorboard/<run>/       SB3 curves (rollout/ep_rew_mean, losses, ...)
    logs/<run>/episodes/          TensorBoard: total reward of every episode + rolling mean
    logs/<run>/episodes.csv       the same per-episode rows, for evaluate.ipynb
    logs/<run>/config.json        the arguments of the run
    models/<run>/best_model.zip   best validation model (seeds 500-599)
    models/<run>/final_model.zip  model at the end of training
    models/checkpoints/<run>/     periodic checkpoints (not committed)
    results/training/<run>/       copy of the logs above, TensorBoard included, made at
                                  the end of training (logs/ is not committed, this is)

Watch it with: uv run tensorboard --logdir logs
or, from another terminal: uv run python tools/progress.py --run <run>

Seeds: training games use traffic seeds 10000 and up, validation games
500-599, and test.py evaluates on 0-499, so no evaluation game is ever
seen during training.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from packet_router_rl.env import RouterEnv
from packet_router_rl.models import policy_kwargs
from packet_router_rl.utils.callbacks import EpisodeLogger

ROOT = Path(__file__).resolve().parent
EPISODE_INFO = ("score", "wave", "won", "crashes", "purges", "leaked", "game_seed")
VALIDATION_SEEDS = (500, 600)


def export_run(run: str, root: Path = ROOT) -> Path:
    """Copy the logs of ``run`` to ``results/training/<run>/``, which is committed.

    Copies episodes.csv, evaluations.npz, config.json, the per-episode
    TensorBoard events (``episodes/``) and the SB3 TensorBoard folders
    (``tensorboard/<run>_N/``). An earlier copy of the same run is replaced.
    """
    src, dst = root / "logs" / run, root / "results" / "training" / run
    if not src.is_dir():
        raise FileNotFoundError(f"no logs for run {run!r} in {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in ("episodes.csv", "evaluations.npz", "config.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    if (src / "episodes").is_dir():
        shutil.copytree(src / "episodes", dst / "episodes")
    pattern = re.compile(rf"{re.escape(run)}_\d+")
    for tb in sorted((root / "logs" / "tensorboard").glob(f"{run}_*")):
        if tb.is_dir() and pattern.fullmatch(tb.name):
            shutil.copytree(tb, dst / "tensorboard" / tb.name)
    return dst


def restore_validation_history(callback: MaskableEvalCallback, path: Path) -> None:
    """On --resume: keep the earlier validation results and the best score.

    Without this the callback would rewrite evaluations.npz from scratch and,
    starting from a best score of -inf, replace best_model.zip with the first
    model it validates even if that model is worse.
    """
    if not path.exists():
        return
    old = np.load(path)
    if old["results"].ndim != 2 or old["results"].shape[1] != callback.n_eval_episodes:
        shutil.move(path, path.with_name("evaluations_before_resume.npz"))  # different game count: keep it aside
    else:
        callback.evaluations_timesteps = [int(t) for t in old["timesteps"]]
        callback.evaluations_results = [list(r) for r in old["results"]]
        callback.evaluations_length = [list(r) for r in old["ep_lengths"]]
    if len(old["results"]):
        callback.best_mean_reward = float(old["results"].mean(axis=1).max())


def linear_schedule(start: float):
    """Learning rate decaying linearly from ``start`` to 0 over training."""
    return lambda progress_remaining: progress_remaining * start


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MaskablePPO on Packet Router.")
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--run", default="ppo", help="run name (folders under logs/ and models/)")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--win-bonus", type=float, default=10.0)
    p.add_argument("--loss-penalty", type=float, default=10.0)
    p.add_argument("--integrity-penalty", type=float, default=0.0, help="extra penalty per integrity point lost")
    p.add_argument("--start-wave", type=int, default=0, help="curriculum: start games at this 0-based wave")
    p.add_argument("--eval-freq", type=int, default=50_000, help="validate every N timesteps (total)")
    p.add_argument("--eval-games", type=int, default=20)
    p.add_argument("--resume", type=Path, help="continue training from a saved model")
    p.add_argument("--progress-bar", action=argparse.BooleanOptionalAction, default=True,
                   help="show a progress bar with the time left (--no-progress-bar to hide it)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))
    reward = {"win_bonus": args.win_bonus, "loss_penalty": args.loss_penalty, "integrity_penalty": args.integrity_penalty}
    log_dir, model_dir = ROOT / "logs" / args.run, ROOT / "models" / args.run
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    env = make_vec_env(
        RouterEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={**reward, "start_wave": args.start_wave},
        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else None,
        monitor_kwargs={"info_keywords": EPISODE_INFO},
    )
    eval_env = make_vec_env(RouterEnv, n_envs=1, seed=args.seed + 1, env_kwargs={**reward, "train_seeds": VALIDATION_SEEDS})

    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, tensorboard_log=str(ROOT / "logs" / "tensorboard"))
    else:
        model = MaskablePPO(
            "MultiInputPolicy",
            env,
            learning_rate=linear_schedule(args.learning_rate),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            policy_kwargs=policy_kwargs(),
            tensorboard_log=str(ROOT / "logs" / "tensorboard"),
            seed=args.seed,
            device="cpu",
            verbose=1,
        )
    validation = MaskableEvalCallback(
        eval_env,
        n_eval_episodes=args.eval_games,
        eval_freq=max(1, args.eval_freq // args.n_envs),
        best_model_save_path=str(model_dir),
        log_path=str(log_dir),
        deterministic=True,
        verbose=1,
    )
    if args.resume:
        restore_validation_history(validation, log_dir / "evaluations.npz")
    callbacks = CallbackList(
        [
            EpisodeLogger(log_dir, resume=bool(args.resume)),
            validation,
            CheckpointCallback(
                save_freq=max(1, 1_000_000 // args.n_envs), save_path=str(ROOT / "models" / "checkpoints" / args.run), name_prefix="ppo"
            ),
        ]
    )
    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=args.run,
                reset_num_timesteps=not args.resume, progress_bar=args.progress_bar)
    model.save(model_dir / "final_model")
    minutes = (time.time() - start) / 60
    env.close()
    eval_env.close()
    exported = export_run(args.run)
    print(f"done: {args.timesteps:,} steps in {minutes:.1f} min -> {model_dir.relative_to(ROOT)}, "
          f"logs copied to {exported.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

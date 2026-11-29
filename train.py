"""Train the RL agent: MaskablePPO with the custom weight-sharing network.

    uv run train.py                               # 10M steps, 8 parallel games
    uv run train.py --timesteps 2000000 --run smoke
    uv run train.py --integrity-penalty 2         # reward shaping variant

Outputs
    logs/tensorboard/<run>/       SB3 curves (rollout/ep_rew_mean, losses, ...)
    logs/<run>/episodes/          TensorBoard: total reward of every episode + rolling mean
    logs/<run>/episodes.csv       the same per-episode rows, for evaluate.ipynb
    logs/<run>/config.json        the arguments of the run
    models/<run>/best_model.zip   best validation model (seeds 500-599)
    models/<run>/final_model.zip  model at the end of training
    models/checkpoints/<run>/     periodic checkpoints (not committed)

Watch it with: uv run tensorboard --logdir logs

Seeds: training games use traffic seeds 10000 and up, validation games
500-599, and test.py evaluates on 0-499, so no evaluation game is ever
seen during training.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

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
    callbacks = CallbackList(
        [
            EpisodeLogger(log_dir),
            MaskableEvalCallback(
                eval_env,
                n_eval_episodes=args.eval_games,
                eval_freq=max(1, args.eval_freq // args.n_envs),
                best_model_save_path=str(model_dir),
                log_path=str(log_dir),
                deterministic=True,
                verbose=1,
            ),
            CheckpointCallback(
                save_freq=max(1, 1_000_000 // args.n_envs), save_path=str(ROOT / "models" / "checkpoints" / args.run), name_prefix="ppo"
            ),
        ]
    )
    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=args.run, reset_num_timesteps=not args.resume)
    model.save(model_dir / "final_model")
    minutes = (time.time() - start) / 60
    print(f"done: {args.timesteps:,} steps in {minutes:.1f} min -> {model_dir.relative_to(ROOT)}")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

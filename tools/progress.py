"""How far along is a training run? Reads the logs train.py writes as it goes.

    uv run python tools/progress.py --run final            # print once
    uv run python tools/progress.py --run final --watch 60 # refresh every 60 s (Ctrl+C to stop)

Shows the steps done, the speed, the estimated time left, the last episodes and
the latest validation result. It only reads files, so it can run at any time in
a second terminal without disturbing the training.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def report(run: str) -> str:
    log_dir = ROOT / "logs" / run
    config_path, episodes_path = log_dir / "config.json", log_dir / "episodes.csv"
    if not config_path.exists():
        return f"no run named {run!r} yet ({config_path} is missing)"
    config = json.loads(config_path.read_text())
    total = int(config["timesteps"])
    started = config_path.stat().st_mtime
    now = time.time()
    lines = [f"run {run!r}, started {datetime.fromtimestamp(started):%d/%m %H:%M}, running for {duration(now - started)}"]

    episodes = pd.read_csv(episodes_path) if episodes_path.exists() and episodes_path.stat().st_size else pd.DataFrame()
    if episodes.empty:
        lines.append("no episode finished yet (the first ones take a minute or two)")
        return "\n".join(lines)

    done = int(episodes["timesteps"].iloc[-1])
    if done >= total and config.get("resume") in (None, "None"):
        lines.append(f"steps   {done:,} / {total:,}: training finished")
    elif config.get("resume") in (None, "None"):
        speed = done / max(1.0, now - started)
        left = (total - done) / speed if speed > 0 else float("inf")
        lines.append(f"steps   {done:,} / {total:,} ({100 * done / total:.1f}%)   {speed:.0f} steps/s   "
                     f"about {duration(left)} left (finish around {datetime.now() + timedelta(seconds=left):%H:%M}; "
                     f"it slows down as games get longer)")
    else:
        lines.append(f"steps   {done:,} in total (resumed run: +{total:,} steps asked; see train.py's progress bar for the time left)")
    last = episodes.tail(100)
    lines.append(f"games   {len(episodes):,} played; last 100: reward {last['total_reward'].mean():.1f}, "
                 f"score {last['score'].mean():.0f}, waves {last['wave'].mean():.2f}, wins {100 * last['won'].mean():.0f}%, "
                 f"purges {last['purges'].mean():.0f}")

    evaluations = log_dir / "evaluations.npz"
    if evaluations.exists():
        ev = np.load(evaluations)
        means = ev["results"].mean(axis=1)
        best = int(means.argmax())
        lines.append(f"valid.  {len(means)} checks; latest {means[-1]:.1f} at {int(ev['timesteps'][-1]):,} steps, "
                     f"best {means[best]:.1f} at {int(ev['timesteps'][best]):,} steps (saved as models/{run}/best_model.zip)")
    idle = now - episodes_path.stat().st_mtime
    if idle > 600:
        lines.append(f"warning: no new episode logged for {duration(idle)}: is train.py still running?")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Progress of a training run.")
    p.add_argument("--run", default="final")
    p.add_argument("--watch", type=int, default=0, help="refresh every N seconds (0: print once)")
    args = p.parse_args(argv)
    while True:
        print(report(args.run), flush=True)
        if not args.watch:
            break
        print()
        time.sleep(args.watch)


if __name__ == "__main__":
    main()

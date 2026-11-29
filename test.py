"""Evaluate the trained RL agent and the rule-based agent (plus a random reference).

    uv run test.py                                   # 500 games per agent, seeds 0-499
    uv run test.py --model models/best_model.zip --games 100

Every agent plays the same traffic seeds, so they face identical games.
Outputs (read by evaluate.ipynb):
    results/evaluation.csv   one row per game
    results/summary.csv      one row per agent (human baseline added if results/human_scores.csv exists)
    results/stats.csv        Mann-Whitney U tests between agents
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from packet_router_rl.utils.evaluation import METRICS, compare, evaluate, summarize

ROOT = Path(__file__).resolve().parent


def human_summary(path: Path) -> pd.DataFrame | None:
    """Summary line for the human baseline games logged by ``play.py --baseline``."""
    if not path.exists():
        return None
    h = pd.read_csv(path)
    h = h[h["outcome"] != "abandoned"]
    if h.empty:
        return None
    return pd.DataFrame(
        [
            {
                "agent": "human",
                "games": len(h),
                "score_mean": h["score"].mean(),
                "score_std": h["score"].std(),
                "score_median": h["score"].median(),
                "score_max": h["score"].max(),
                "win_rate": (h["outcome"] == "won").mean(),
                "waves_survived_mean": h["waves_reached"].where(h["outcome"] != "won", h["waves_reached"]).mean(),
                "integrity_left_mean": h["integrity"].mean(),
                "delivery_rate_mean": h["delivery_rate"].mean(),
                "red_block_rate_mean": h["red_block_rate"].mean(),
                "red_leaked_mean": h["red_leaked"].mean(),
                "crashes_mean": h["server_crashes"].mean(),
                "purges_mean": h["purges"].mean(),
                "hot_ratio_mean": h["hot_ratio"].mean(),
                "actions_per_s_mean": h["actions_per_s"].mean(),
            }
        ]
    ).round(4)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate the agents on the same seeds.")
    p.add_argument("--model", type=Path, default=ROOT / "models" / "best_model.zip")
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--agents", nargs="+", default=["rl", "rule", "random"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

    seeds = range(args.first_seed, args.first_seed + args.games)
    agents = list(args.agents)
    if "rl" in agents and not args.model.exists():
        print(f"no model at {args.model}: skipping the RL agent (train it with train.py)")
        agents.remove("rl")

    frames = []
    for name in agents:
        start = time.time()
        rows = evaluate(name, seeds, args.model if name == "rl" else None, args.workers)
        frames.append(rows)
        print(f"{name:<7} {len(rows)} games in {time.time() - start:5.1f}s  "
              f"score {rows['score'].mean():7.1f}  wins {100 * rows['won'].mean():5.1f}%  waves {rows['waves_survived'].mean():.2f}")
    results = pd.concat(frames, ignore_index=True)

    summary = summarize(results)
    human = human_summary(ROOT / "results" / "human_scores.csv")
    if human is not None:
        summary = pd.concat([summary, human], ignore_index=True)

    tests = [
        compare(results, a, b, metric)
        for i, a in enumerate(agents)
        for b in agents[i + 1:]
        for metric in ("score", "waves_survived", "total_reward")
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "evaluation.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(args.out / "stats.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n", summary.to_string(index=False))
        if tests:
            print("\n", pd.DataFrame(tests).to_string(index=False))
    print(f"\nwrote {args.out / 'evaluation.csv'}, summary.csv and stats.csv")
    print("metrics:", ", ".join(METRICS))


if __name__ == "__main__":
    main()

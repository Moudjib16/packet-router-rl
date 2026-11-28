"""Headless mode: play whole games without a window.

A *policy* is any callable ``policy(game) -> iterable of Action`` that is asked
for its actions before every tick. Two simple reference policies are included:
``idle`` (never acts) and ``random`` (random toggles and purges).

Command line::

    uv run python -m packet_router_rl.game.headless --policy random --episodes 20
"""

from __future__ import annotations

import argparse
import random
import statistics
from typing import Callable, Iterable

from .config import DEFAULT_CONFIG, GameConfig
from .engine import N_ROUTERS, Action, Game
from .entities import PacketKind
from .events import EventKind, LossReason

Policy = Callable[[Game], Iterable[Action]]


def idle_policy(game: Game) -> list[Action]:
    return []


class RandomPolicy:
    """Toggles a random gate with probability ``p_toggle`` and purges with ``p_purge`` each tick."""

    def __init__(self, seed: int | None = None, p_toggle: float = 0.2, p_purge: float = 0.02) -> None:
        self.rng = random.Random(seed)
        self.p_toggle = p_toggle
        self.p_purge = p_purge

    def __call__(self, game: Game) -> list[Action]:
        actions = []
        if self.rng.random() < self.p_toggle:
            actions.append(Action.toggle(self.rng.randrange(N_ROUTERS)))
        if self.rng.random() < self.p_purge:
            actions.append(Action.purge(self.rng.randrange(N_ROUTERS)))
        return actions


POLICIES: dict[str, Callable[[int], Policy]] = {
    "idle": lambda seed: idle_policy,
    "random": lambda seed: RandomPolicy(seed),
}


def run_episode(policy: Policy, seed: int, config: GameConfig = DEFAULT_CONFIG) -> Game:
    """Play one full game and return it (finished)."""
    game = Game(config, seed=seed)
    while not game.done:
        for action in policy(game):
            game.apply(action)
        game.step()
    return game


def summarize(game: Game) -> dict[str, float | int | str]:
    """Flat statistics of a game, ready for a table or a CSV row."""
    c, losses, spawned = game.counts, game.losses, game.spawned
    valid_spawned = spawned[PacketKind.NORMAL] + spawned[PacketKind.PRIORITY]
    delivered = c[EventKind.DELIVERED] + c[EventKind.PRIORITY_ON_TIME] + c[EventKind.PRIORITY_LATE]
    red_resolved = c[EventKind.QUARANTINED] + c[EventKind.PURGED] + c[EventKind.LEAKED]
    yellow_done = c[EventKind.PRIORITY_ON_TIME] + c[EventKind.PRIORITY_LATE]
    return {
        "seed": game.seed,
        "outcome": game.outcome.value,
        "waves_reached": game.wave + 1,
        "ticks": game.tick,
        "score": game.score,
        "integrity": game.integrity,
        "spawned_green": spawned[PacketKind.NORMAL],
        "spawned_yellow": spawned[PacketKind.PRIORITY],
        "spawned_red": spawned[PacketKind.MALICIOUS],
        "delivered_green": c[EventKind.DELIVERED],
        "yellow_on_time": c[EventKind.PRIORITY_ON_TIME],
        "yellow_late": c[EventKind.PRIORITY_LATE],
        "red_quarantined": c[EventKind.QUARANTINED],
        "red_purged": c[EventKind.PURGED],
        "red_leaked": c[EventKind.LEAKED],
        "lost_to_quarantine": losses[LossReason.SENT_TO_QUARANTINE],
        "lost_server_down": losses[LossReason.SERVER_DOWN],
        "lost_crash_wipe": losses[LossReason.CRASH_WIPE],
        "lost_entry_full": losses[LossReason.ENTRY_FULL],
        "server_crashes": c[EventKind.SERVER_CRASH],
        "purges": c[EventKind.PURGE],
        "toggles": c[EventKind.TOGGLE],
        "delivery_rate": delivered / valid_spawned if valid_spawned else 0.0,
        "yellow_on_time_rate": c[EventKind.PRIORITY_ON_TIME] / yellow_done if yellow_done else 0.0,
        "red_block_rate": (c[EventKind.QUARANTINED] + c[EventKind.PURGED]) / red_resolved
        if red_resolved
        else 0.0,
    }


def evaluate(make_policy: Callable[[int], Policy], seeds: Iterable[int], config: GameConfig = DEFAULT_CONFIG):
    """Summaries of one game per seed, with a fresh policy for each game."""
    return [summarize(run_episode(make_policy(seed), seed, config)) for seed in seeds]


def _print_report(name: str, rows: list[dict]) -> None:
    def mean(key: str) -> float:
        return statistics.fmean(float(r[key]) for r in rows)

    wins = sum(r["outcome"] == "won" for r in rows)
    print(f"\npolicy={name}  games={len(rows)}  wins={wins}")
    print(f"{'seed':>5} {'outcome':>8} {'wave':>5} {'score':>7} {'integ':>6} {'deliv%':>7} {'block%':>7} {'crash':>6}")
    for r in rows:
        print(
            f"{r['seed']:>5} {r['outcome']:>8} {r['waves_reached']:>5} {r['score']:>7} "
            f"{r['integrity']:>6} {100 * r['delivery_rate']:>6.1f}% {100 * r['red_block_rate']:>6.1f}% "
            f"{r['server_crashes']:>6}"
        )
    print(
        f"{'mean':>5} {'':>8} {mean('waves_reached'):>5.1f} {mean('score'):>7.1f} "
        f"{mean('integrity'):>6.1f} {100 * mean('delivery_rate'):>6.1f}% "
        f"{100 * mean('red_block_rate'):>6.1f}% {mean('server_crashes'):>6.1f}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play games without a window and print statistics.")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="random")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0, help="first seed; games use seed, seed+1, ...")
    args = parser.parse_args(argv)
    seeds = range(args.seed, args.seed + args.episodes)
    _print_report(args.policy, evaluate(POLICIES[args.policy], seeds))


if __name__ == "__main__":
    main()

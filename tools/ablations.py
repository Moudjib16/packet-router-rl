"""Does each original mechanic matter? Turn one rule (or one ability of the
rule-based agent) off at a time and compare against the full game.

    uv run python tools/ablations.py              # 100 games per variant
    uv run python tools/ablations.py --games 30   # quicker

Games use seeds 500 and up, never the evaluation seeds 0-499. Results are
printed and written to results/ablations.csv (the notebook plots them).
"""

from __future__ import annotations

import argparse
import csv
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from packet_router_rl.agents import RuleBasedAgent
from packet_router_rl.game import EventKind, Game, GameConfig, apply_index

ROOT = Path(__file__).resolve().parents[1]
FIRST_SEED = 500

# name -> (question it answers, game settings changed, agent options)
VARIANTS: dict[str, tuple[str, dict, dict]] = {
    "full game": ("reference", {}, {}),
    # Twist 1: server overheat
    "crash costs no integrity": ("does the overheat twist matter?", {"crash_integrity": 0}, {}),
    "always the fastest server": ("is sending everything to S1 a trap?", {}, {"server_choice": "fastest"}),
    "always fastest, crash costs no integrity": ("...and is it the crash that punishes it?", {"crash_integrity": 0}, {"server_choice": "fastest"}),
    # Twist 2: thermal firewall
    "purges cause no heat": ("does heat limit purging?", {"purge_heat": 0, "purge_self_heat": 0}, {}),
    "neighbours not heated": ("does heating the neighbours matter?", {"purge_heat": 0}, {}),
    # Twist 3: quarantine vs purge
    "never purge (Q only)": ("is quarantine enough on its own?", {}, {"use_purge": False}),
    "never use Q (purge only)": ("is purging enough on its own?", {}, {"use_quarantine": False}),
    # Layout and anti-stalling rules
    "layer-1 gates never moved": ("do layer-1 gates matter?", {}, {"use_layer1": False}),
    "no final flush": ("does the clock still save a jammed network?", {"final_flush_ticks": 0}, {}),
}


def play(job: tuple[str, int]) -> dict:
    name, seed = job
    _, settings, options = VARIANTS[name]
    game = Game(replace(GameConfig(), **settings), seed=seed)
    agent = RuleBasedAgent(**options)
    while not game.done:
        apply_index(game, agent.act(game))
        game.step()
        game.step()
    c = game.counts
    return {
        "variant": name,
        "seed": seed,
        "won": game.outcome.value == "won",
        "waves": game.wave + 1,
        "score": game.score,
        "leaked": c[EventKind.LEAKED],
        "crashes": c[EventKind.SERVER_CRASH],
        "purges": c[EventKind.PURGE],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=100, help="games per variant")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ablations.csv")
    args = parser.parse_args(argv)

    jobs = [(name, FIRST_SEED + k) for name in VARIANTS for k in range(args.games)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play, jobs, chunksize=8))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'variant':<42} {'wins':>6} {'waves':>6} {'score':>6} {'crashes':>8} {'purges':>7}   question")
    for name, (question, _, _) in VARIANTS.items():
        games = [r for r in rows if r["variant"] == name]
        mean = lambda key: statistics.fmean(r[key] for r in games)  # noqa: E731
        print(
            f"{name:<42} {100 * mean('won'):5.1f}% {mean('waves'):6.2f} {mean('score'):6.0f} "
            f"{mean('crashes'):8.2f} {mean('purges'):7.1f}   {question}"
        )
    print(f"\n{len(rows)} games -> {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

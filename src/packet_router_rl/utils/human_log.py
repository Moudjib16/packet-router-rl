"""Human baseline log: one CSV row per game played with ``play.py --baseline``.

Every started game is written, including games abandoned before the end, so
the baseline cannot be cherry-picked. The columns extend the headless summary
(``game.headless.summarize``) with who played and how fast they acted.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from ..game import Game
from ..game.headless import summarize

EXTRA_FIELDS = ("player", "abandoned", "actions", "actions_per_s", "hot_ratio", "played_at")


def baseline_row(game: Game, player: str, actions: int, hot_ticks: int, abandoned: bool) -> dict:
    """Summary of one human game. ``actions`` counts the actions that changed the
    game; ``hot_ticks`` sums, over the ticks played, the routers that were hot."""
    row = summarize(game)
    if abandoned:
        row["outcome"] = "abandoned"
    seconds = game.tick * game.config.tick_seconds
    row.update(
        player=player,
        abandoned=abandoned,
        actions=actions,
        actions_per_s=round(actions / seconds, 3) if seconds else 0.0,
        hot_ratio=round(hot_ticks / (6 * game.tick), 4) if game.tick else 0.0,
        played_at=datetime.now().isoformat(timespec="seconds"),
    )
    return row


def append_row(path: Path, row: dict) -> None:
    """Append ``row`` to the CSV at ``path``, writing the header for a new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)

"""Where everything sits on the 1280x720 logical canvas."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pygame

from ..game import topology as topo

WIDTH, HEIGHT = 1280, 720
HUD_HEIGHT = 64
FOOTER_TOP = 684

ROWS = (208, 378, 548)  # y of the three lanes
ENTRY_X, LAYER1_X, LAYER2_X = 74, 336, 656
ENTRY_W, ENTRY_H = 58, 42
ROUTER_RADIUS = 27

CARD_X, CARD_W, CARD_H = 1006, 250, 118
CARD_GAP = 20

Point = tuple[float, float]


def _unit(a: Point, b: Point) -> Point:
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy) or 1.0
    return dx / d, dy / d


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy or 1.0
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


@dataclass
class Layout:
    node: dict[str, Point] = field(default_factory=dict)  # centre of every node
    cards: dict[str, pygame.Rect] = field(default_factory=dict)  # S1..S3, Q
    entries: dict[str, pygame.Rect] = field(default_factory=dict)
    link_ends: list[tuple[Point, Point]] = field(default_factory=list)  # per link
    cells: list[list[Point]] = field(default_factory=list)  # per link, per cell

    @classmethod
    def build(cls, link_length: int) -> Layout:
        lay = cls()
        for i, name in enumerate(topo.ENTRIES):
            lay.node[name] = (ENTRY_X, ROWS[i])
            lay.entries[name] = pygame.Rect(0, 0, ENTRY_W, ENTRY_H)
            lay.entries[name].center = (ENTRY_X, ROWS[i])
        for i, name in enumerate(topo.LAYER1):
            lay.node[name] = (LAYER1_X, ROWS[i])
        for i, name in enumerate(topo.LAYER2):
            lay.node[name] = (LAYER2_X, ROWS[i])

        n = len(topo.SINKS)
        total = n * CARD_H + (n - 1) * CARD_GAP
        top = HUD_HEIGHT + (FOOTER_TOP - HUD_HEIGHT - total) // 2
        for i, name in enumerate(topo.SINKS):
            rect = pygame.Rect(CARD_X, top + i * (CARD_H + CARD_GAP), CARD_W, CARD_H)
            lay.cards[name] = rect
            lay.node[name] = rect.center

        # Links arriving at a card are spread along its left edge, ordered by source height.
        arrival: dict[int, Point] = {}
        for sink in topo.SINKS:
            incoming = sorted(topo.SINK_INPUT_LINKS[sink], key=lambda i: lay.node[topo.LINKS[i][0]][1])
            rect = lay.cards[sink]
            spread = 30
            for k, link_id in enumerate(incoming):
                offset = (k - (len(incoming) - 1) / 2) * spread
                arrival[link_id] = (rect.left - 4, rect.centery + offset)

        for link_id, (src, dst) in enumerate(topo.LINKS):
            if dst in lay.cards:
                end = arrival[link_id]
            else:
                end = None
            a, b = lay.node[src], end or lay.node[dst]
            ux, uy = _unit(a, b)
            if src in lay.entries:
                start = (a[0] + ENTRY_W / 2 + 6, a[1])
            else:
                start = (a[0] + ux * (ROUTER_RADIUS + 12), a[1] + uy * (ROUTER_RADIUS + 12))
            if end is None:
                end = (b[0] - ux * (ROUTER_RADIUS + 12), b[1] - uy * (ROUTER_RADIUS + 12))
            lay.link_ends.append((start, end))
            lay.cells.append(
                [
                    (
                        start[0] + (end[0] - start[0]) * (c + 0.5) / link_length,
                        start[1] + (end[1] - start[1]) * (c + 0.5) / link_length,
                    )
                    for c in range(link_length)
                ]
            )
        return lay

    def output_at(self, pos: Point, slack: float = 9) -> tuple[str, int] | None:
        """The router output link under ``pos``, as (router name, output index).

        Where links cross, the closest one wins.
        """
        best, best_d = None, slack
        for name in topo.ROUTERS:
            for o, link_id in enumerate(topo.ROUTER_OUTPUT_LINKS[name]):
                d = _segment_distance(pos, *self.link_ends[link_id])
                if d <= best_d:
                    best, best_d = (name, o), d
        return best

    def router_at(self, pos: Point, slack: float = 10) -> str | None:
        """Name of the router under ``pos`` (with a little slack), if any."""
        for name in topo.ROUTERS:
            x, y = self.node[name]
            if math.hypot(pos[0] - x, pos[1] - y) <= ROUTER_RADIUS + slack:
                return name
        return None

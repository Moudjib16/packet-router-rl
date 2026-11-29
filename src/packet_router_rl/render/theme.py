"""Colours, fonts and sizes of the interactive view."""

from __future__ import annotations

import pygame

from ..game.entities import PacketKind

Color = tuple[int, int, int]

# --- palette: dark network-operations look -------------------------------------
BG: Color = (10, 14, 24)
GRID_DOT: Color = (26, 33, 50)
PANEL: Color = (18, 24, 38)
PANEL_HI: Color = (26, 34, 52)
BORDER: Color = (40, 51, 76)
TEXT: Color = (226, 232, 240)
TEXT_DIM: Color = (128, 141, 166)
TEXT_FAINT: Color = (78, 90, 116)

ACCENT: Color = (56, 189, 248)  # active gates and links
LINK_IDLE: Color = (36, 46, 68)
LINK_ENTRY: Color = (44, 74, 104)
CELL: Color = (24, 31, 48)
CELL_EDGE: Color = (37, 47, 70)

# Interface states. The packet colours (green, yellow, red) are kept for
# packets only, so a coloured border never reads as a kind of traffic:
#   normal state -> quiet text colours, nothing lights up
#   positive outcome, prompts -> ACCENT
#   overload and threats on their way -> WARNING orange (also the heat colour)
#   damage (crash, leak, breach) -> DANGER red, the colour of the attack causing it
FIREWALL: Color = (167, 139, 250)  # purge
HOT: Color = (251, 146, 60)
WARNING: Color = HOT
DANGER: Color = (239, 68, 68)

PACKET_COLORS: dict[PacketKind, Color] = {
    PacketKind.NORMAL: (74, 222, 128),  # green
    PacketKind.PRIORITY: (250, 204, 21),  # yellow
    PacketKind.MALICIOUS: (248, 72, 94),  # red
}
PACKET_NAMES: dict[PacketKind, str] = {
    PacketKind.NORMAL: "Normal",
    PacketKind.PRIORITY: "Priority",
    PacketKind.MALICIOUS: "Malicious",
}

# --- sizes -------------------------------------------------------------------------
PACKET_SIZE = 15
CELL_SIZE = 19


def lerp_color(a: Color, b: Color, t: float) -> Color:
    t = max(0.0, min(1.0, t))
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t), int(a[2] + (b[2] - a[2]) * t))


def heat_color(heat: float, heat_max: float) -> Color:
    """Cool cyan -> orange -> red as a router heats up."""
    t = heat / heat_max if heat_max else 0.0
    if t < 0.5:
        return lerp_color(ACCENT, HOT, t * 2)
    return lerp_color(HOT, DANGER, (t - 0.5) * 2)


class Fonts:
    """Lazily created fonts plus a cache of rendered text."""

    UI = "segoeui,helveticaneue,helvetica,arial,dejavusans"
    MONO = "consolas,menlo,dejavusansmono,couriernew"

    def __init__(self) -> None:
        self._fonts: dict[tuple[str, int, bool], pygame.font.Font] = {}
        self._cache: dict[tuple, pygame.Surface] = {}

    def get(self, size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
        key = (self.MONO if mono else self.UI, size, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont(key[0], size, bold=bold)
        return self._fonts[key]

    def text(self, text: str, size: int, color: Color, bold: bool = False, mono: bool = False) -> pygame.Surface:
        key = (text, size, color, bold, mono)
        surf = self._cache.get(key)
        if surf is None:
            if len(self._cache) > 1024:
                self._cache.clear()
            surf = self.get(size, bold, mono).render(text, True, color)
            self._cache[key] = surf
        return surf

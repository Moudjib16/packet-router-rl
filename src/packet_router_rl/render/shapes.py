"""Antialiased drawing helpers, including the three packet shapes.

Each packet type has its own shape as well as its own colour, so the game
stays readable with colour blindness: square = normal, diamond = priority,
triangle = malicious.
"""

from __future__ import annotations

import math

import pygame
import pygame.gfxdraw

from ..game.entities import PacketKind
from .theme import BG, PACKET_COLORS, Color

Point = tuple[float, float]


def polygon(surface: pygame.Surface, points: list[Point], color: Color) -> None:
    pts = [(round(x), round(y)) for x, y in points]
    pygame.gfxdraw.filled_polygon(surface, pts, color)
    pygame.gfxdraw.aapolygon(surface, pts, color)


def circle(surface: pygame.Surface, center: Point, radius: float, color: Color) -> None:
    x, y, r = round(center[0]), round(center[1]), round(radius)
    pygame.gfxdraw.filled_circle(surface, x, y, r, color)
    pygame.gfxdraw.aacircle(surface, x, y, r, color)


def ring(surface: pygame.Surface, center: Point, radius: float, color: Color, width: int = 2) -> None:
    pygame.draw.circle(surface, color, (round(center[0]), round(center[1])), round(radius), width)
    pygame.gfxdraw.aacircle(surface, round(center[0]), round(center[1]), round(radius), color)


def arc(surface: pygame.Surface, center: Point, radius: float, color: Color, fraction: float, width: int = 3) -> None:
    """Clockwise arc from 12 o'clock covering ``fraction`` of the circle."""
    if fraction <= 0:
        return
    steps = max(2, int(48 * fraction))
    pts = []
    for i in range(steps + 1):
        a = -math.pi / 2 + 2 * math.pi * fraction * i / steps
        pts.append((center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)))
    pygame.draw.lines(surface, color, False, pts, width)


def packet_points(kind: PacketKind, center: Point, size: float) -> list[Point]:
    x, y = center
    h = size / 2
    if kind is PacketKind.NORMAL:  # square
        h *= 0.86
        return [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
    if kind is PacketKind.PRIORITY:  # diamond
        h *= 1.12
        return [(x, y - h), (x + h, y), (x, y + h), (x - h, y)]
    # triangle pointing up
    h *= 1.1
    return [(x, y - h), (x + h, y + h * 0.8), (x - h, y + h * 0.8)]


def packet(surface: pygame.Surface, kind: PacketKind, center: Point, size: float, late: bool = False, alpha: int = 255) -> None:
    """Draw a packet. A late priority packet is drawn hollow."""
    color = PACKET_COLORS[kind]
    pts = packet_points(kind, center, size)
    if alpha < 255:
        pad = int(size) + 4
        layer = pygame.Surface((pad * 2, pad * 2), pygame.SRCALPHA)
        local = [(px - center[0] + pad, py - center[1] + pad) for px, py in pts]
        polygon(layer, local, (*color, alpha))
        surface.blit(layer, (center[0] - pad, center[1] - pad))
        return
    polygon(surface, pts, color)
    if late:
        inner = packet_points(kind, center, size * 0.45)
        polygon(surface, inner, BG)


def rounded_rect(surface: pygame.Surface, rect: pygame.Rect, color: Color, radius: int = 8, width: int = 0) -> None:
    pygame.draw.rect(surface, color, rect, width=width, border_radius=radius)


def glow(surface: pygame.Surface, center: Point, radius: float, color: Color, alpha: int) -> None:
    """Soft translucent disc, used for flashes and highlights."""
    if alpha <= 0 or radius <= 0:
        return
    r = int(radius)
    layer = pygame.Surface((r * 2 + 2, r * 2 + 2), pygame.SRCALPHA)
    pygame.gfxdraw.filled_circle(layer, r + 1, r + 1, r, (*color, max(0, min(255, alpha))))
    surface.blit(layer, (center[0] - r - 1, center[1] - r - 1))


def translucent_rect(surface: pygame.Surface, rect: pygame.Rect, color: Color, alpha: int, radius: int = 0) -> None:
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, (*color, max(0, min(255, alpha))), layer.get_rect(), border_radius=radius)
    surface.blit(layer, rect.topleft)

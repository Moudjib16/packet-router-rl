"""Menus: title screen, settings, pause panel and the "3, 2, 1" countdown.

``Menu`` is the model (items and the focused one); ``MenuView`` draws menus
on the 1280x720 canvas and records each item's rectangle, so mouse hover and
clicks can be mapped back to items. Keyboard and mouse share one focus: the
mouse moves it, and the keyboard always has something selected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pygame

from ..game.entities import PacketKind
from . import shapes
from .layout import CARD_X, FOOTER_TOP, HEIGHT, HUD_HEIGHT, WIDTH
from .theme import (
    ACCENT,
    BG,
    BORDER,
    PANEL,
    PANEL_HI,
    TEXT,
    TEXT_DIM,
    TEXT_FAINT,
    Color,
    Fonts,
    lerp_color,
)

COUNTDOWN_STEP = 0.6  # seconds per number
COUNTDOWN_SECONDS = 3 * COUNTDOWN_STEP


def _ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


@dataclass
class MenuItem:
    key: str
    label: str
    hint: str = ""
    value: str | None = None  # settings rows show their value on the right


@dataclass
class Menu:
    items: list[MenuItem]
    focus: int = 0
    rects: list[pygame.Rect] = field(default_factory=list)  # filled when drawn
    opened_at: float | None = None
    _highlight_y: float | None = None
    _last_draw: float | None = None

    @property
    def current(self) -> MenuItem:
        return self.items[self.focus]

    def item(self, key: str) -> MenuItem:
        return next(i for i in self.items if i.key == key)

    def open(self, now: float) -> None:
        """Play the entry animation from ``now``."""
        self.opened_at = now
        self._highlight_y = None

    def move(self, step: int) -> None:
        self.focus = (self.focus + step) % len(self.items)

    def index_at(self, pos: tuple[float, float]) -> int | None:
        for i, rect in enumerate(self.rects):
            if rect.collidepoint(pos):
                return i
        return None


class MenuView:
    def __init__(self) -> None:
        self.fonts = Fonts()
        self._shade = self._make_shade()
        self._dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        self._dim.fill((*BG, 178))
        self._spaced_cache: dict[tuple, pygame.Surface] = {}

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _make_shade() -> pygame.Surface:
        """Dark on the left where the menu sits, letting the live network show on the right."""
        surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        surf.fill((*BG, 255))
        t = np.clip((np.arange(WIDTH) - 470) / 640, 0, 1)
        columns = 251 - 136 * t * t * (3 - 2 * t)  # opaque behind the menu, lighter on the right
        edge = np.clip(1 - np.minimum(np.arange(HEIGHT), HEIGHT - 1 - np.arange(HEIGHT)) / 110, 0, 1)
        rows = 235 * edge**2  # darker top and bottom edges
        alpha = pygame.surfarray.pixels_alpha(surf)
        alpha[:] = np.maximum(columns[:, None], rows[None, :]).astype(np.uint8)
        del alpha  # release the surface lock
        return surf

    def _spaced(self, text: str, size: int, color: Color, spacing: int) -> pygame.Surface:
        """Letter-spaced bold text."""
        key = (text, size, color, spacing)
        surf = self._spaced_cache.get(key)
        if surf is None:
            glyphs = [self.fonts.text(ch, size, color, bold=True) for ch in text]
            w = sum(g.get_width() for g in glyphs) + spacing * (len(glyphs) - 1)
            surf = pygame.Surface((max(1, w), max(g.get_height() for g in glyphs)), pygame.SRCALPHA)
            x = 0
            for g in glyphs:
                surf.blit(g, (x, 0))
                x += g.get_width() + spacing
            self._spaced_cache[key] = surf
        return surf

    def _keys_hint(self, surface: pygame.Surface, pairs: list[tuple[str, str]], x: int, y: int) -> None:
        """Key caps followed by what they do: [Enter] select   [Esc] back."""
        for cap, what in pairs:
            label = self.fonts.text(cap, 12, TEXT_DIM, bold=True)
            box = label.get_rect(midleft=(x, y)).inflate(14, 8)
            box.left = x
            shapes.rounded_rect(surface, box, PANEL_HI, 6)
            shapes.rounded_rect(surface, box, BORDER, 6, width=1)
            surface.blit(label, label.get_rect(center=box.center))
            text = self.fonts.text(what, 13, TEXT_FAINT)
            surface.blit(text, text.get_rect(midleft=(box.right + 8, y)))
            x = box.right + 8 + text.get_width() + 26

    def _draw_items(self, surface: pygame.Surface, menu: Menu, x: int, y: int, w: int, now: float, h: int = 52, gap: int = 10) -> None:
        dt = 0.0 if menu._last_draw is None else max(0.0, min(0.1, now - menu._last_draw))
        menu._last_draw = now
        menu.rects = [pygame.Rect(x, y + i * (h + gap), w, h) for i in range(len(menu.items))]

        # The highlight glides to the focused item.
        target = float(menu.rects[menu.focus].y)
        if menu._highlight_y is None:
            menu._highlight_y = target
        menu._highlight_y += (target - menu._highlight_y) * (1 - math.exp(-dt * 18))
        hl = pygame.Rect(x, round(menu._highlight_y), w, h)
        shapes.rounded_rect(surface, hl, PANEL_HI, 12)
        shapes.rounded_rect(surface, hl, lerp_color(PANEL_HI, ACCENT, 0.4), 12, width=1)
        shapes.rounded_rect(surface, pygame.Rect(hl.x + 10, hl.y + 14, 4, h - 28), ACCENT, 2)

        for i, (item, rect) in enumerate(zip(menu.items, menu.rects)):
            enter = 1.0 if menu.opened_at is None else _ease_out((now - menu.opened_at - 0.05 * i) / 0.35)
            if enter <= 0:
                continue
            dx = round(-28 * (1 - enter))
            focused = i == menu.focus
            color = lerp_color(BG, TEXT if focused else TEXT_DIM, enter)
            label = self.fonts.text(item.label, 20, color, bold=True)
            surface.blit(label, label.get_rect(midleft=(rect.x + 28 + dx, rect.centery)))
            if item.value is not None:
                text = f"‹   {item.value}   ›" if focused else item.value
                value = self.fonts.text(text, 16, lerp_color(BG, ACCENT if focused else TEXT_DIM, enter), bold=True)
                surface.blit(value, value.get_rect(midright=(rect.right - 22 + dx, rect.centery)))
            elif focused:
                cx, cy = rect.right - 26 + dx, rect.centery
                shapes.polygon(surface, [(cx - 5, cy - 7), (cx + 4, cy), (cx - 5, cy + 7)], lerp_color(BG, ACCENT, enter))

    # ------------------------------------------------------------------ screens
    def draw_title(self, surface: pygame.Surface, menu: Menu, now: float, last_result: str | None = None) -> None:
        surface.blit(self._shade, (0, 0))
        x = 96
        surface.blit(self._spaced("NETWORK DEFENSE", 12, ACCENT, 3), (x + 2, 112))
        surface.blit(self.fonts.text("PACKET ROUTER", 64, TEXT, bold=True), (x - 3, 128))
        pulse = 0.5 + 0.5 * math.sin(now * 2.2)
        shapes.rounded_rect(surface, pygame.Rect(x, 225, 44, 4), lerp_color(ACCENT, TEXT, 0.25 * pulse), 2)
        surface.blit(self._spaced("CYBER DEFENSE", 18, ACCENT, 4), (x + 58, 215))
        tagline = self.fonts.text("Route the traffic. Stop the attacks. Keep the servers alive.", 16, TEXT_DIM)
        surface.blit(tagline, (x, 256))

        lx = x
        for kind, text in ((PacketKind.NORMAL, "Deliver"), (PacketKind.PRIORITY, "Deliver fast"), (PacketKind.MALICIOUS, "Block")):
            shapes.packet(surface, kind, (lx + 7, 304), 13)
            label = self.fonts.text(text, 13, TEXT_DIM)
            surface.blit(label, label.get_rect(midleft=(lx + 20, 304)))
            lx += 20 + label.get_width() + 26

        self._draw_items(surface, menu, x, 344, 340, now)
        hint = self.fonts.text(menu.current.hint, 14, TEXT_DIM)
        surface.blit(hint, (x + 4, menu.rects[-1].bottom + 20))

        if last_result:
            card = pygame.Rect(0, 0, 300, 62)
            card.topright = (WIDTH - 28, 28)
            shapes.rounded_rect(surface, card, PANEL, 12)
            shapes.rounded_rect(surface, card, BORDER, 12, width=1)
            surface.blit(self._spaced("LAST GAME", 11, TEXT_DIM, 2), (card.x + 16, card.y + 12))
            surface.blit(self.fonts.text(last_result, 15, TEXT, bold=True), (card.x + 16, card.y + 30))

        self._keys_hint(surface, [("↑ ↓", "choose"), ("Enter", "select"), ("Esc", "quit")], x, FOOTER_TOP + 8)

    def draw_settings(self, surface: pygame.Surface, menu: Menu, now: float) -> None:
        surface.blit(self._shade, (0, 0))
        x = 96
        surface.blit(self._spaced("PACKET ROUTER", 12, ACCENT, 3), (x + 2, 112))
        surface.blit(self.fonts.text("Settings", 44, TEXT, bold=True), (x - 2, 128))
        surface.blit(self.fonts.text("Changes apply right away.", 16, TEXT_DIM), (x, 192))
        self._draw_items(surface, menu, x, 244, 460, now)
        hint = self.fonts.text(menu.current.hint, 14, TEXT_DIM)
        surface.blit(hint, (x + 4, menu.rects[-1].bottom + 20))
        self._keys_hint(surface, [("↑ ↓", "choose"), ("← →", "change"), ("Esc", "back")], x, FOOTER_TOP + 8)

    def draw_backdrop(self, surface: pygame.Surface) -> None:
        surface.blit(self._shade, (0, 0))

    def draw_pause(self, surface: pygame.Surface, menu: Menu, now: float, subtitle: str) -> None:
        surface.blit(self._dim, (0, 0))
        n = len(menu.items)
        panel = pygame.Rect(0, 0, 420, 136 + n * 62 + 44)
        panel.center = (WIDTH // 2, HEIGHT // 2)
        shapes.rounded_rect(surface, panel, PANEL, 18)
        shapes.rounded_rect(surface, panel, BORDER, 18, width=2)
        title = self._spaced("PAUSED", 26, TEXT, 6)
        surface.blit(title, title.get_rect(center=(panel.centerx, panel.top + 50)))
        sub = self.fonts.text(subtitle, 14, TEXT_DIM)
        surface.blit(sub, sub.get_rect(center=(panel.centerx, panel.top + 86)))
        self._draw_items(surface, menu, panel.x + 40, panel.top + 116, panel.width - 80, now)
        hint = self.fonts.text("Esc: resume", 13, TEXT_FAINT)
        surface.blit(hint, hint.get_rect(center=(panel.centerx, panel.bottom - 28)))

    def draw_countdown(self, surface: pygame.Surface, remaining: float) -> None:
        """Big "3, 2, 1" over the network while the first tick waits."""
        if remaining <= 0:
            return
        field_rect = pygame.Rect(0, HUD_HEIGHT, CARD_X - 16, FOOTER_TOP - HUD_HEIGHT)
        shapes.translucent_rect(surface, field_rect, BG, 120)
        number = math.ceil(remaining / COUNTDOWN_STEP)
        frac = (remaining - (number - 1) * COUNTDOWN_STEP) / COUNTDOWN_STEP  # 1 -> 0 per number
        center = field_rect.center

        shapes.glow(surface, center, 86, ACCENT, 26)
        shapes.ring(surface, center, 86, lerp_color(BG, BORDER, 0.9), 3)
        shapes.arc(surface, center, 86, ACCENT, frac, 4)

        pop = 1.0 + 0.45 * max(0.0, frac - 0.75) / 0.25  # starts large, settles fast
        base = self.fonts.text(str(number), 96, TEXT, bold=True)
        size = (round(base.get_width() * pop), round(base.get_height() * pop))
        digit = pygame.transform.smoothscale(base, size) if pop > 1.001 else base
        surface.blit(digit, digit.get_rect(center=(center[0], center[1] - 4)))
        ready = self._spaced("GET READY", 14, TEXT_DIM, 4)
        surface.blit(ready, ready.get_rect(center=(center[0], center[1] + 122)))

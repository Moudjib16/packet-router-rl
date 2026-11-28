"""The game window: everything is drawn on a fixed 1280x720 canvas, which is
scaled (with letterboxing) to whatever size the window has."""

from __future__ import annotations

import os
import sys

import pygame

from .layout import HEIGHT, WIDTH
from .theme import BG


def _enable_dpi_awareness() -> None:
    """On Windows, ask for real pixels so the window is not blurred by display scaling."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def _initial_size() -> tuple[int, int]:
    """Largest comfortable window: native size, or a clean multiple on big screens."""
    try:
        desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    except (pygame.error, IndexError):
        return WIDTH, HEIGHT
    fit = min(desk_w * 0.92 / WIDTH, desk_h * 0.86 / HEIGHT)
    if fit < 1:
        scale = fit
    else:
        scale = max(s for s in (1.0, 1.5, 2.0, 2.5, 3.0) if s <= fit)
    return int(WIDTH * scale), int(HEIGHT * scale)


class Window:
    def __init__(self, title: str) -> None:
        _enable_dpi_awareness()
        os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
        pygame.mixer.pre_init(44100, -16, 2, 512)  # small buffer: sounds follow clicks closely
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode(_initial_size(), pygame.RESIZABLE)
        self.canvas = pygame.Surface((WIDTH, HEIGHT)).convert()
        self._view = pygame.Rect(0, 0, WIDTH, HEIGHT)
        self._update_view()

    def _update_view(self) -> None:
        sw, sh = self.screen.get_size()
        scale = min(sw / WIDTH, sh / HEIGHT)
        w, h = max(1, int(WIDTH * scale)), max(1, int(HEIGHT * scale))
        self._view = pygame.Rect((sw - w) // 2, (sh - h) // 2, w, h)

    def handle_resize(self) -> None:
        self.screen = pygame.display.get_surface()
        self._update_view()

    def to_canvas(self, pos: tuple[int, int]) -> tuple[float, float]:
        """Window pixel -> canvas coordinate."""
        v = self._view
        return ((pos[0] - v.x) * WIDTH / v.w, (pos[1] - v.y) * HEIGHT / v.h)

    def present(self, offset: tuple[int, int] = (0, 0)) -> None:
        """Show the canvas, moved by ``offset`` canvas pixels (screen shake)."""
        v = self._view
        dx, dy = round(offset[0] * v.w / WIDTH), round(offset[1] * v.h / HEIGHT)
        if (dx, dy) != (0, 0) or v.topleft != (0, 0):
            self.screen.fill(BG)
        if v.size == (WIDTH, HEIGHT):
            self.screen.blit(self.canvas, (v.x + dx, v.y + dy))
        else:
            scaled = pygame.transform.smoothscale(self.canvas, v.size)
            self.screen.blit(scaled, (v.x + dx, v.y + dy))
        pygame.display.flip()

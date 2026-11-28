"""Sound effects, synthesised at start-up with numpy (no audio files to ship).

Every sound is a short envelope-shaped tone or noise burst. ``Sfx`` never
raises: on a machine without an audio device (CI, a server, the dummy SDL
driver failing) it stays silent and the game runs the same.

Loudness: each sound is normalised to a modest peak (at most 0.45 of full
scale) so that a few of them playing together do not clip.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import pygame
from scipy.signal import lfilter

RATE = 44100

Wave = np.ndarray  # float32 mono samples in [-1, 1]


# --- building blocks --------------------------------------------------------------
def _t(duration: float) -> np.ndarray:
    return np.arange(int(RATE * duration), dtype=np.float32) / RATE


def _envelope(n: int, attack: float = 0.005, release: float = 0.05) -> np.ndarray:
    """Linear attack, exponential-ish release, so nothing clicks at the edges."""
    env = np.ones(n, dtype=np.float32)
    a = max(1, min(n, int(RATE * attack)))
    r = max(1, min(n - a, int(RATE * release)))
    env[:a] = np.linspace(0, 1, a, dtype=np.float32)
    env[n - r :] *= np.linspace(1, 0, r, dtype=np.float32) ** 2
    return env


def _tone(f0: float, duration: float, f1: float | None = None, shape: str = "sine") -> Wave:
    """A tone sliding exponentially from ``f0`` to ``f1`` Hz."""
    t = _t(duration)
    f1 = f0 if f1 is None else f1
    freq = f0 * (f1 / f0) ** (t / max(duration, 1e-6))
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    if shape == "square":
        wave = np.sign(np.sin(phase)) * 0.6
    elif shape == "triangle":
        wave = 2 / np.pi * np.arcsin(np.sin(phase))
    elif shape == "saw":
        wave = 2 * ((phase / (2 * np.pi)) % 1.0) - 1
    else:
        wave = np.sin(phase)
    return wave.astype(np.float32)


def _noise(duration: float, seed: int = 0) -> Wave:
    return np.random.default_rng(seed).uniform(-1, 1, int(RATE * duration)).astype(np.float32)


def _lowpass(wave: Wave, amount: float) -> Wave:
    """One-pole low-pass; ``amount`` in (0, 1], smaller = darker."""
    return lfilter([amount], [1.0, amount - 1.0], wave).astype(np.float32)


def _seq(*parts: Wave, gap: float = 0.0) -> Wave:
    silence = np.zeros(int(RATE * gap), dtype=np.float32)
    chunks: list[Wave] = []
    for i, p in enumerate(parts):
        if i:
            chunks.append(silence)
        chunks.append(p)
    return np.concatenate(chunks)


def _mix(*parts: Wave) -> Wave:
    n = max(len(p) for p in parts)
    out = np.zeros(n, dtype=np.float32)
    for p in parts:
        out[: len(p)] += p
    return out


def _shaped(wave: Wave, attack: float = 0.004, release: float = 0.05) -> Wave:
    return wave * _envelope(len(wave), attack, release)


# --- the sounds ---------------------------------------------------------------------
def _toggle() -> Wave:
    return _shaped(_tone(900, 0.045, 1350, "triangle"), 0.002, 0.03)


def _purge() -> Wave:
    zap = _shaped(_tone(1600, 0.26, 180, "square"), 0.002, 0.18) * 0.5
    hiss = _shaped(_noise(0.32, 1) * np.linspace(1, 0, int(RATE * 0.32), dtype=np.float32), 0.002, 0.2)
    return _mix(zap, hiss * 0.6)


def _deny() -> Wave:
    beep = _shaped(_tone(170, 0.06, shape="square"), 0.002, 0.02)
    return _seq(beep, beep, gap=0.04)


def _deliver(freq: float) -> Callable[[], Wave]:
    return lambda: _shaped(_tone(freq, 0.05), 0.002, 0.04)


def _priority() -> Wave:
    return _seq(_shaped(_tone(1568, 0.06), 0.002, 0.03), _shaped(_tone(2093, 0.09), 0.002, 0.07))


def _quarantine() -> Wave:
    return _shaped(_tone(190, 0.1, 90), 0.002, 0.07)


def _lost() -> Wave:
    return _shaped(_tone(260, 0.09, 170, "triangle"), 0.002, 0.06)


def _leak() -> Wave:
    a = _shaped(_tone(330, 0.11, shape="saw"), 0.002, 0.02)
    b = _shaped(_tone(247, 0.16, shape="saw"), 0.002, 0.08)
    return _lowpass(_seq(a, b), 0.35)


def _crash() -> Wave:
    boom = _shaped(_tone(130, 0.7, 38), 0.002, 0.5)
    rumble = _shaped(_lowpass(_noise(0.7, 2), 0.08), 0.002, 0.5) * 2.5
    return _mix(boom, rumble)


def _recovered() -> Wave:
    return _seq(_shaped(_tone(523, 0.07, shape="triangle")), _shaped(_tone(784, 0.11, shape="triangle")), gap=0.02)


def _wave() -> Wave:
    notes = [_shaped(_tone(f, 0.12, shape="triangle"), 0.003, 0.08) for f in (523, 659, 784)]
    return _seq(*notes, gap=0.015)


def _ddos_warning() -> Wave:
    hi = _shaped(_tone(880, 0.09, shape="square"), 0.002, 0.02)
    lo = _shaped(_tone(660, 0.09, shape="square"), 0.002, 0.02)
    return _lowpass(_seq(hi, lo, hi, lo, gap=0.01), 0.5)


def _win() -> Wave:
    notes = [_shaped(_tone(f, 0.14, shape="triangle"), 0.003, 0.1) for f in (523, 659, 784, 1047)]
    return _seq(*notes, gap=0.02)


def _lose() -> Wave:
    notes = [_shaped(_tone(f, 0.2, f * 0.94, "saw"), 0.003, 0.15) for f in (392, 330, 262)]
    return _lowpass(_seq(*notes, gap=0.03), 0.3)


def _ui_move() -> Wave:
    return _shaped(_tone(1250, 0.03, 1400), 0.002, 0.02)


def _ui_select() -> Wave:
    return _seq(_shaped(_tone(660, 0.05, shape="triangle"), 0.002, 0.03), _shaped(_tone(990, 0.08, shape="triangle"), 0.002, 0.06))


def _count() -> Wave:
    return _shaped(_tone(660, 0.1), 0.003, 0.07)


def _go() -> Wave:
    return _mix(_shaped(_tone(990, 0.22), 0.003, 0.18), _shaped(_tone(1485, 0.22), 0.003, 0.18) * 0.4)


# name -> (builder, peak level, minimum seconds between two plays)
RECIPES: dict[str, tuple[Callable[[], Wave], float, float]] = {
    "toggle": (_toggle, 0.22, 0.0),
    "purge": (_purge, 0.35, 0.0),
    "deny": (_deny, 0.22, 0.15),
    "deliver_0": (_deliver(1319), 0.09, 0.0),
    "deliver_1": (_deliver(1480), 0.09, 0.0),
    "deliver_2": (_deliver(1568), 0.09, 0.0),
    "priority": (_priority, 0.16, 0.08),
    "quarantine": (_quarantine, 0.28, 0.06),
    "lost": (_lost, 0.16, 0.12),
    "leak": (_leak, 0.32, 0.12),
    "crash": (_crash, 0.45, 0.2),
    "recovered": (_recovered, 0.2, 0.1),
    "wave": (_wave, 0.2, 0.5),
    "ddos_warning": (_ddos_warning, 0.22, 0.5),
    "win": (_win, 0.3, 1.0),
    "lose": (_lose, 0.3, 1.0),
    "ui_move": (_ui_move, 0.12, 0.03),
    "ui_select": (_ui_select, 0.2, 0.05),
    "count": (_count, 0.22, 0.2),
    "go": (_go, 0.25, 0.2),
}
DELIVER_VARIANTS = ("deliver_0", "deliver_1", "deliver_2")
DELIVER_INTERVAL = 0.07  # deliveries share one throttle, whichever variant plays


class Sfx:
    """Plays the game's sound effects; silent if audio is unavailable or muted."""

    def __init__(self, enabled: bool = True, muted: bool = False) -> None:
        self.muted = muted
        self.available = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._last: dict[str, float] = {}
        self._deliver_turn = 0
        if enabled:
            self._load()

    def _load(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(RATE, -16, 2, 512)
            _, _, channels = pygame.mixer.get_init()
            pygame.mixer.set_num_channels(24)
            for name, (build, peak, _) in RECIPES.items():
                wave = build()
                wave = wave / (np.max(np.abs(wave)) or 1.0) * peak
                pcm = (wave * 32767).astype(np.int16)
                if channels > 1:
                    pcm = np.repeat(pcm[:, None], channels, axis=1)
                self._sounds[name] = pygame.sndarray.make_sound(np.ascontiguousarray(pcm))
            self.available = True
        except (pygame.error, ValueError, TypeError, NotImplementedError):
            self._sounds.clear()
            self.available = False

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted and self.available:
            pygame.mixer.stop()
        return self.muted

    def play(self, name: str, now: float | None = None) -> bool:
        """Play ``name`` unless it played too recently. Returns True if it played."""
        if self.muted or not self.available:
            return False
        now = time.monotonic() if now is None else now
        if name == "deliver":
            key, interval = "deliver", DELIVER_INTERVAL
            name = DELIVER_VARIANTS[self._deliver_turn % len(DELIVER_VARIANTS)]
        else:
            key, interval = name, RECIPES[name][2]
        if now - self._last.get(key, -1e9) < interval:
            return False
        self._last[key] = now
        self._deliver_turn += key == "deliver"
        self._sounds[name].play()
        return True

    def play_all(self, names: Iterable[str], now: float | None = None) -> None:
        for name in names:
            self.play(name, now)

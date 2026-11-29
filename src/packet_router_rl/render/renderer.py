"""Draws a ``Game`` on a pygame surface.

The renderer only reads the game. Call ``on_tick(events, now)`` after each
``game.step()`` and ``sync(now)`` after applying actions, then ``draw()`` every
frame with ``alpha`` = fraction of the current tick already elapsed, so packets
glide smoothly between cells.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import pygame

from ..game import Game, Outcome
from ..game import topology as topo
from ..game.entities import PacketKind, Router, Server
from ..game.events import Event, EventKind
from . import shapes
from .audio import Sfx
from .layout import (
    FOOTER_TOP,
    HEIGHT,
    HUD_HEIGHT,
    LAYER1_X,
    LAYER2_X,
    ROUTER_RADIUS,
    WIDTH,
    Layout,
    Point,
)
from .theme import (
    ACCENT,
    BG,
    BORDER,
    CELL,
    CELL_EDGE,
    DANGER,
    FIREWALL,
    GRID_DOT,
    HOT,
    LINK_ENTRY,
    LINK_IDLE,
    PACKET_COLORS,
    PACKET_NAMES,
    PACKET_SIZE,
    PANEL,
    PANEL_HI,
    TEXT,
    TEXT_DIM,
    TEXT_FAINT,
    WARNING,
    Color,
    Fonts,
    heat_color,
    lerp_color,
)

SERVER_TAGS = {"S1": "FAST", "S2": "MEDIUM", "S3": "SLOW"}


@dataclass
class _Popup:
    text: str
    color: Color
    pos: Point
    t0: float


@dataclass
class _Effect:
    kind: str  # "purge", "toggle", "flash", "deny"
    target: str  # node name
    color: Color
    t0: float
    duration: float


@dataclass
class _Particle:
    x: float
    y: float
    vx: float
    vy: float
    t0: float
    life: float
    color: Color
    size: float
    spin: float


# Screen shake (Eiserloh's trauma model): events add trauma, shake = trauma^2.
TRAUMA_DECAY = 1.6  # trauma lost per second (real time, so it decays while paused)
SHAKE_MAX = (12.0, 8.0)  # pixels on the 1280x720 canvas at trauma 1
TRAUMA = {"purge": 0.3, "leak": 0.5, "crash": 0.7, "lost_game": 1.0}
PARTICLE_DRAG = 5.0  # 1/s
MAX_PARTICLES = 400


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


# Sound of each event kind (deliveries share one throttled voice, see audio.py).
EVENT_SOUNDS: dict[EventKind, str] = {
    EventKind.TOGGLE: "toggle",
    EventKind.PURGE: "purge",
    EventKind.DELIVERED: "deliver",
    EventKind.PRIORITY_LATE: "deliver",
    EventKind.PRIORITY_ON_TIME: "priority",
    EventKind.QUARANTINED: "quarantine",
    EventKind.LOST: "lost",
    EventKind.LEAKED: "leak",
    EventKind.SERVER_CRASH: "crash",
    EventKind.SERVER_RECOVERED: "recovered",
    EventKind.WAVE_START: "wave",
}


class Renderer:
    def __init__(self, game: Game, sfx: Sfx | None = None, shake: float = 1.0) -> None:
        self.sfx = sfx
        self.shake_strength = shake  # 0 turns screen shake off
        self.shake: tuple[int, int] = (0, 0)  # canvas offset to apply when presenting
        self.help_prompt = "Press Space or click to play"
        self.quick_help = False  # show the short quick-start panel instead of all the rules
        self.mode_label = ""  # e.g. "BASELINE", shown as a HUD chip
        self.end_hint = "R: replay this seed     N: new game     Esc: quit"
        self._rng = random.Random(0)  # visual effects only, never the game
        self.fonts = Fonts()
        self.layout = Layout.build(game.config.link_length)
        self._grid = self._make_grid()
        self._vignette = self._make_vignette()
        self.attach(game)

    # ---------------------------------------------------------------- state sync
    def attach(self, game: Game) -> None:
        """Start drawing ``game`` (also after a reset)."""
        self.game = game
        self._cur = self._positions()
        self._prev = dict(self._cur)
        self._popups: list[_Popup] = []
        self._effects: list[_Effect] = []
        self._seen: set[int] = set()
        self._banner: tuple[str, str, Color, float, float] | None = None  # title, sub, colour, start, duration
        self._leak_t0 = -1e9
        self._started_wave = -1
        self._ended = game.done
        self._warned: set[tuple[int, int]] = set()  # (start, entry) of announced bursts
        self._banner_flush = False
        self._particles: list[_Particle] = []
        self._pulses: dict[str, tuple[Color, float]] = {}  # card name -> (colour, start)
        self._pip_losses: list[tuple[int, float]] = []  # (pip index, start)
        self._shown_integrity = game.integrity
        self._trauma = 0.0
        self._shake_t = 0.0
        self._last_draw: float | None = None
        self.shake = (0, 0)
        self._blade: dict[int, float] = {}  # router index -> drawn switch-blade angle (radians)
        self._last_world_draw: float | None = None

    def on_tick(self, events: list[Event], now: float) -> None:
        self._prev = self._cur
        self._cur = self._positions()
        self._react([e for e in events if id(e) not in self._seen], now)
        self._seen.clear()
        game = self.game
        for burst in game.schedule.upcoming_bursts(game.tick, game.config.ddos_warning_ticks):
            if (burst.start, burst.entry) not in self._warned:
                self._warned.add((burst.start, burst.entry))
                self._effects.append(_Effect("flash", topo.ENTRIES[burst.entry], DANGER, now, 0.6))
                self._sound("ddos_warning", now)
        cfg = game.config
        if (
            not game.done
            and game.tick < cfg.total_ticks
            and cfg.in_rest(game.tick)
            and not cfg.in_rest(game.tick - 1)
            and game.wave < cfg.n_waves - 1
        ):
            self._banner = (f"WAVE {game.wave + 1} CLEARED", self._next_wave_preview(game.wave + 1), TEXT, now, 2.4)
        if game.flushing and self._banner_flush is False:
            self._banner_flush = True
            self._banner = ("FINAL FLUSH", "No new traffic: clear the red packets still in the network", TEXT, now, 3.0)
        if self.game.done and not self._ended:
            self._ended = True
            won = self.game.outcome is Outcome.WON
            self._sound("win" if won else "lose", now)
            if not won:
                self.add_trauma(TRAUMA["lost_game"])

    def add_trauma(self, amount: float) -> None:
        """Hits add trauma; they never reset it."""
        self._trauma = min(1.0, self._trauma + amount)

    def deny(self, router: int, now: float) -> None:
        """Feedback for a purge refused because the router is still too hot."""
        name = topo.ROUTERS[router]
        left = self.game.purge_cooldown_left(router) * self.game.config.tick_seconds
        self._effects.append(_Effect("deny", name, DANGER, now, 0.35))
        self._popups.append(_Popup(f"too hot, {left:0.1f}s", TEXT_DIM, self._popup_anchor(name), now))
        self._sound("deny", now)

    def _burst(
        self,
        pos: Point,
        n: int,
        colors: tuple[Color, ...],
        now: float,
        speed: float,
        life: float,
        size: float,
        spread: float = math.tau,
        heading: float = 0.0,
    ) -> None:
        """Spawn ``n`` shards flying out of ``pos`` (within ``spread`` radians of ``heading``)."""
        rng = self._rng
        for _ in range(n):
            angle = heading + rng.uniform(-spread / 2, spread / 2)
            v = speed * rng.uniform(0.4, 1.0)
            self._particles.append(
                _Particle(
                    x=pos[0],
                    y=pos[1],
                    vx=v * math.cos(angle),
                    vy=v * math.sin(angle),
                    t0=now,
                    life=life * rng.uniform(0.6, 1.0),
                    color=rng.choice(colors),
                    size=size * rng.uniform(0.6, 1.0),
                    spin=rng.uniform(-9, 9),
                )
            )
        del self._particles[:-MAX_PARTICLES]

    def _next_wave_preview(self, wave: int) -> str:
        """One line about 0-based ``wave``: traffic, red share and DDoS bursts."""
        cfg = self.game.config
        per_second = len(topo.ENTRIES) * cfg.spawn_rate(wave) / cfg.tick_seconds
        text = f"Next: {per_second:.1f} packets/s, {100 * cfg.mix(wave)[2]:.0f}% red"
        bursts = cfg.ddos_bursts(wave)
        if bursts:
            text += f", {bursts} DDoS burst{'s' if bursts > 1 else ''}"
        return text

    def _sound(self, name: str, now: float) -> None:
        if self.sfx is not None:
            self.sfx.play(name, now)

    def sync(self, now: float) -> None:
        """React to events of actions applied since the last tick (instant feedback)."""
        new = [e for e in self.game.pending_events if id(e) not in self._seen]
        self._seen.update(id(e) for e in new)
        self._react(new, now)

    def router_at(self, pos: Point) -> int | None:
        name = self.layout.router_at(pos)
        return topo.ROUTERS.index(name) if name else None

    def output_at(self, pos: Point) -> tuple[int, int] | None:
        """(router index, output index) of the output link under ``pos``, if any."""
        if self.layout.router_at(pos):
            return None  # routers take priority over the links leaving them
        hit = self.layout.output_at(pos)
        return (topo.ROUTERS.index(hit[0]), hit[1]) if hit else None

    def _positions(self) -> dict[int, Point]:
        pos: dict[int, Point] = {}
        for link_id, link in enumerate(self.game.links):
            for c, packet in enumerate(link.cells):
                if packet is not None:
                    pos[packet.pid] = self.layout.cells[link_id][c]
        for router in self.game.routers:
            if router.slot is not None:
                pos[router.slot.pid] = self.layout.node[router.name]
        return pos

    def _popup_anchor(self, node: str) -> Point:
        if node in self.layout.cards:
            rect = self.layout.cards[node]
            return (rect.left - 28, rect.top + 16)
        if node in self.layout.entries:
            rect = self.layout.entries[node]
            return (rect.centerx, rect.top - 14)
        x, y = self.layout.node[node]
        return (x, y - ROUTER_RADIUS - 30)

    def _react(self, events: list[Event], now: float) -> None:
        points: dict[str, int] = defaultdict(int)
        sounds: dict[str, None] = {}  # one sound per kind per batch, in event order
        trauma = 0.0  # strongest hit of the batch: a burst of leaks shakes once
        for e in events:
            if e.points:
                points[e.node] += e.points
            k = e.kind
            if k in EVENT_SOUNDS:
                sounds[EVENT_SOUNDS[k]] = None
            if k is EventKind.PURGE:
                self._effects.append(_Effect("purge", e.node, FIREWALL, now, 0.5))
                trauma = max(trauma, TRAUMA["purge"])
            elif k is EventKind.PURGED:
                pos = self._cur.get(e.pid, self.layout.node[e.node])
                self._burst(pos, 7, (PACKET_COLORS[PacketKind.MALICIOUS], FIREWALL), now, 150, 0.5, 6)
            elif k is EventKind.TOGGLE:
                self._effects.append(_Effect("toggle", e.node, ACCENT, now, 0.25))
            elif k in (EventKind.DELIVERED, EventKind.PRIORITY_ON_TIME, EventKind.PRIORITY_LATE):
                kind = PacketKind.PRIORITY if k is EventKind.PRIORITY_ON_TIME else PacketKind.NORMAL
                color = PACKET_COLORS[kind]  # the card flashes the colour of what arrived
                self._pulses[e.node] = (color, now)
            elif k is EventKind.QUARANTINED:
                self._pulses[e.node] = (FIREWALL, now)
            elif k is EventKind.LEAKED:
                self._effects.append(_Effect("flash", e.node, DANGER, now, 0.7))
                if now - self._leak_t0 > 0.4:  # at most 2.5 red edge flashes per second
                    self._leak_t0 = now
                if e.node in self.layout.cards:  # reached a server or breached Q
                    rect = self.layout.cards[e.node]
                    self._burst((rect.left, rect.centery), 12, (DANGER, HOT), now, 220, 0.6, 7, spread=2.4, heading=math.pi)
                else:  # overflowed a jammed entry
                    rect = self.layout.entries[e.node]
                    self._burst(rect.center, 12, (DANGER, HOT), now, 200, 0.6, 7)
                trauma = max(trauma, TRAUMA["leak"])
            elif k is EventKind.SERVER_CRASH:
                self._effects.append(_Effect("flash", e.node, DANGER, now, 1.2))
                self._popups.append(_Popup("CRASH", DANGER, self._popup_anchor(e.node), now))
                self._burst(self.layout.cards[e.node].center, 30, (DANGER, HOT, TEXT), now, 260, 0.9, 8)
                trauma = max(trauma, TRAUMA["crash"])
            elif k is EventKind.SERVER_RECOVERED:
                self._popups.append(_Popup("ONLINE", ACCENT, self._popup_anchor(e.node), now))
            elif k is EventKind.DDOS_BURST:
                self._effects.append(_Effect("flash", e.node, DANGER, now, 1.0))
            elif k is EventKind.WAVE_START:
                wave = self.game.config.wave_of(e.tick)
                self._start_banner(wave, now)
        for node, total in points.items():
            if node:
                color = TEXT if total > 0 else (DANGER if total <= -5 else TEXT_DIM)
                text = f"+{total}" if total > 0 else f"−{-total}"
                self._popups.append(_Popup(text, color, self._popup_anchor(node), now))
        if self.sfx is not None:
            self.sfx.play_all(sounds, now)
        if trauma:
            self.add_trauma(trauma)
        integrity = self.game.integrity
        if integrity < self._shown_integrity:
            self._pip_losses.extend((i, now) for i in range(integrity, self._shown_integrity))
        self._shown_integrity = integrity

    def _start_banner(self, wave: int, now: float) -> None:
        cfg = self.game.config
        if wave == self._started_wave:
            return
        self._started_wave = wave
        lesson = self.lessons().get(wave)
        # A wave that teaches something new keeps its banner up longer.
        self._banner = (f"WAVE {wave + 1}", lesson or "", TEXT, now, 4.5 if lesson else 2.4)

    def lessons(self) -> dict[int, str]:
        """One new idea per wave (0-based wave -> banner line), so the rules are
        learned in play rather than all at once on the help screen."""
        cfg = self.game.config
        first_red = next((w for w in range(cfg.n_waves) if cfg.mix(w)[2] > 0), 1)
        ddos = cfg.ddos_first_wave - 1
        lessons = {
            0: "Click a link to route a router's packets along it. Spread them over the servers",
            first_red: "Red packets appear: steer them through R4 or R6 into quarantine (Q)",
            first_red + 1: "Q fills up: right-click a router to purge the red around it. Purging heats it up",
            ddos + 1: "Traffic is rising: a server that fills up crashes and costs 1 integrity",
            ddos: "DDoS bursts begin: 8 red packets in a row from one entry. Watch the warnings",
            cfg.n_waves - 1: "Final wave",
        }
        return {w: text for w, text in lessons.items() if 0 <= w < cfg.n_waves}

    # --------------------------------------------------------------------- draw
    def draw(
        self,
        surface: pygame.Surface,
        alpha: float,
        now: float,
        *,
        paused: bool = False,
        speed: float = 1.0,
        hover: int | None = None,
        hover_output: tuple[int, int] | None = None,
        show_help: bool = False,
    ) -> None:
        self._update_shake(now)
        # Hovering a router or an output link previews what a click would do.
        preview = None
        if hover is not None and not show_help and not self.game.done:
            preview = self.game.routers[hover]
        if show_help or self.game.done:
            hover_output = None
        self.draw_world(surface, alpha, now, preview, hover_output)
        self._draw_popups(surface, now)
        self._draw_hud(surface, now, paused, speed)
        self._draw_footer(surface)
        self._draw_banner(surface, now)
        if self.game.done:
            self._draw_end(surface)
        elif show_help:
            self.draw_help(surface, quick=self.quick_help)
        elif hover is not None:
            self._draw_tooltip(surface, self.game.routers[hover])
        elif hover_output is not None:
            self._draw_select_tag(surface, *hover_output)

    def draw_world(
        self,
        surface: pygame.Surface,
        alpha: float,
        now: float,
        preview: Router | None = None,
        hover_output: tuple[int, int] | None = None,
    ) -> None:
        """The network alone (no HUD, footer or overlays); the menu draws it as a backdrop."""
        hover = preview.index if preview is not None else None
        dt = 0.0 if self._last_world_draw is None else max(0.0, min(0.1, now - self._last_world_draw))
        self._last_world_draw = now
        self._swing_blades(dt)
        surface.blit(self._grid, (0, 0))
        if preview is not None:
            self._draw_action_halos(surface, preview)
        if hover_output is not None:
            router, output = hover_output
            a, b = self.layout.link_ends[self.game.routers[router].outputs[output]]
            self._thick_line(surface, a, b, 14, lerp_color(BG, ACCENT, 0.45))
            hover = router
        self._draw_links(surface, now)
        self._draw_entries(surface, now)
        for router in self.game.routers:
            self._draw_router_body(surface, router, now, hover == router.index)
        if preview is not None:
            self._draw_heat_preview(surface, preview)
        self._draw_packets(surface, alpha, self._purge_zone_reds(preview) if preview else set())
        for router in self.game.routers:
            self._draw_router_labels(surface, router)
        for server in self.game.servers:
            self._draw_server(surface, server, now)
        self._draw_quarantine(surface, now)
        self._draw_card_pulses(surface, now)
        self._draw_particles(surface, now)
        self._draw_effects(surface, now)

    def _update_shake(self, now: float) -> None:
        dt = 0.0 if self._last_draw is None else max(0.0, min(0.1, now - self._last_draw))
        self._last_draw = now
        self._trauma = max(0.0, self._trauma - TRAUMA_DECAY * dt)
        amount = self._trauma * self._trauma * self.shake_strength
        if amount <= 0:
            self.shake = (0, 0)
            return
        self._shake_t += dt * 30.0
        # Summed sines at unrelated rates: a smooth wobble, not per-frame noise.
        self.shake = (
            round(SHAKE_MAX[0] * amount * math.sin(self._shake_t * 1.7)),
            round(SHAKE_MAX[1] * amount * math.sin(self._shake_t * 2.3)),
        )

    # background ----------------------------------------------------------------
    def _make_grid(self) -> pygame.Surface:
        surf = pygame.Surface((WIDTH, HEIGHT))
        surf.fill(BG)
        step = 24
        for y in range(HUD_HEIGHT + step // 2, FOOTER_TOP, step):
            for x in range(step // 2, WIDTH, step):
                surf.set_at((x, y), GRID_DOT)
        # faint lane titles
        for x, label in ((74, "ENTRIES"), (LAYER1_X, "LAYER 1"), (LAYER2_X, "LAYER 2"), (1131, "SERVERS")):
            text = self.fonts.text(label, 11, TEXT_FAINT, bold=True)
            surf.blit(text, text.get_rect(center=(x, HUD_HEIGHT + 22)))
        return surf

    def _make_vignette(self) -> pygame.Surface:
        surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for i in range(28):
            a = int(110 * (1 - i / 28) ** 2)
            pygame.draw.rect(surf, (*DANGER, a), pygame.Rect(i, i, WIDTH - 2 * i, HEIGHT - 2 * i), 1)
        return surf

    # links ---------------------------------------------------------------------
    def _thick_line(self, surface, a: Point, b: Point, width: float, color: Color) -> None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / d * width / 2, dx / d * width / 2
        shapes.polygon(surface, [(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny), (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)], color)

    def _active_links(self) -> set[int]:
        active = set(topo.ENTRY_LINK.values())
        active.update(r.output_link for r in self.game.routers)
        return active

    def _draw_links(self, surface, now: float) -> None:
        active = self._active_links()
        entry_links = set(topo.ENTRY_LINK.values())
        # inactive first, so active links are drawn on top where they cross
        order = sorted(range(len(self.game.links)), key=lambda i: i in active)
        # Figure and ground: live routes and packets stand out; links a gate does
        # not use, and empty cells, stay in the background.
        idle = lerp_color(BG, LINK_IDLE, 0.75)
        for i in order:
            a, b = self.layout.link_ends[i]
            if i in entry_links:
                color, width = LINK_ENTRY, 3
            elif i in active:
                color, width = lerp_color(LINK_IDLE, ACCENT, 0.7), 3
            else:
                color, width = idle, 2
            self._thick_line(surface, a, b, width, color)
            self._arrow_head(surface, a, b, color if i not in active else lerp_color(LINK_IDLE, ACCENT, 0.9))
            if i in active:
                self._flow_dots(surface, a, b, now, ACCENT if i not in entry_links else lerp_color(LINK_ENTRY, ACCENT, 0.5))
        for i in range(len(self.game.links)):
            dot = lerp_color(BG, ACCENT, 0.45) if i in active else lerp_color(BG, CELL_EDGE, 1.2)
            for x, y in self.layout.cells[i]:
                shapes.circle(surface, (x, y), 2.5 if i in active else 2, dot)

    def _arrow_head(self, surface, a: Point, b: Point, color: Color) -> None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        tip = (b[0] + ux * 2, b[1] + uy * 2)
        base = (b[0] - ux * 9, b[1] - uy * 9)
        shapes.polygon(surface, [tip, (base[0] - uy * 6, base[1] + ux * 6), (base[0] + uy * 6, base[1] - ux * 6)], color)

    def _flow_dots(self, surface, a: Point, b: Point, now: float, color: Color) -> None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        spacing = 26.0
        offset = (now * 36.0) % spacing
        dist = offset
        while dist < d - 10:
            t = dist / d
            p = (a[0] + dx * t, a[1] + dy * t)
            pygame.draw.circle(surface, color, (round(p[0]), round(p[1])), 1)
            dist += spacing

    # action preview -------------------------------------------------------------
    def _purge_zone_reds(self, router: Router) -> set[int]:
        """Ids of the red packets a purge at ``router`` would destroy right now."""
        reds = set()
        if router.slot is not None and router.slot.kind is PacketKind.MALICIOUS:
            reds.add(router.slot.pid)
        for link_id in router.inputs:
            reds.update(p.pid for p in self.game.links[link_id].packets() if p.kind is PacketKind.MALICIOUS)
        return reds

    def _draw_action_halos(self, surface, router: Router) -> None:
        """Under the links: violet = purge zone, blue = where a left-click points the gate."""
        ready = self.game.can_purge(router.index)
        zone = lerp_color(BG, FIREWALL, 0.4 if ready else 0.14)
        for link_id in router.inputs:
            a, b = self.layout.link_ends[link_id]
            self._thick_line(surface, a, b, 16, zone)
        nxt = router.outputs[(router.gate + 1) % len(router.outputs)]
        a, b = self.layout.link_ends[nxt]
        self._thick_line(surface, a, b, 12, lerp_color(BG, ACCENT, 0.28))

    def _draw_heat_preview(self, surface, router: Router) -> None:
        """Mark the routers a purge would heat up."""
        if not self.game.can_purge(router.index):
            return
        heat = self.game.config.purge_heat
        for name in topo.NEIGHBOURS[router.name]:
            x, y = self.layout.node[name]
            shapes.ring(surface, (x, y), ROUTER_RADIUS + 12, lerp_color(BG, HOT, 0.8), 1)
            tag = self.fonts.text(f"+{heat} heat", 11, HOT, bold=True)
            box = tag.get_rect(midleft=(x + ROUTER_RADIUS + 16, y - ROUTER_RADIUS + 2)).inflate(10, 4)
            shapes.rounded_rect(surface, box, PANEL, 7)
            shapes.rounded_rect(surface, box, lerp_color(PANEL, HOT, 0.6), 7, width=1)
            surface.blit(tag, tag.get_rect(center=box.center))

    # nodes ---------------------------------------------------------------------
    def _draw_entries(self, surface, now: float) -> None:
        game = self.game
        bursting = {topo.ENTRIES[b.entry] for b in game.schedule.active_bursts(game.tick)}
        incoming = {
            topo.ENTRIES[b.entry]: b.start - game.tick
            for b in game.schedule.upcoming_bursts(game.tick, game.config.ddos_warning_ticks)
        }
        for i, name in enumerate(topo.ENTRIES):
            rect = self.layout.entries[name]
            shapes.rounded_rect(surface, rect, PANEL, 8)
            if name in bursting:
                pulse = 0.5 + 0.5 * math.sin(now * 10)
                shapes.rounded_rect(surface, rect.inflate(6, 6), lerp_color(PANEL, DANGER, 0.5 + 0.5 * pulse), 10, width=2)
            elif name in incoming:
                pulse = 0.5 + 0.5 * math.sin(now * 6)
                shapes.rounded_rect(surface, rect.inflate(6, 6), lerp_color(PANEL, WARNING, 0.35 + 0.5 * pulse), 10, width=2)
                secs = incoming[name] * game.config.tick_seconds
                text = self.fonts.text(f"DDoS in {secs:0.1f}s", 12, WARNING, bold=True, mono=True)
                box = text.get_rect(midbottom=(rect.centerx, rect.top - 10)).inflate(30, 6)
                shapes.rounded_rect(surface, box, PANEL, 9)
                shapes.rounded_rect(surface, box, WARNING, 9, width=1)
                shapes.packet(surface, PacketKind.MALICIOUS, (box.left + 12, box.centery), 8)
                surface.blit(text, text.get_rect(midleft=(box.left + 21, box.centery)))
            shapes.rounded_rect(surface, rect, BORDER, 8, width=2)
            label = self.fonts.text(name, 16, TEXT, bold=True)
            surface.blit(label, label.get_rect(center=rect.center))
            waiting = len(self.game.backlog[i])
            if waiting:
                limit = game.config.entry_backlog_limit
                text = self.fonts.text(f"{waiting}/{limit} waiting", 12, DANGER, bold=True)
                box = text.get_rect(midtop=(rect.centerx, rect.bottom + 8)).inflate(24, 6)
                shapes.rounded_rect(surface, box, PANEL, 9)
                shapes.rounded_rect(surface, box, DANGER, 9, width=1)
                shapes.packet(surface, PacketKind.MALICIOUS, (box.left + 11, box.centery), 8)
                surface.blit(text, text.get_rect(midleft=(box.left + 19, box.centery)))

    def _output_angle(self, router: Router, output: int) -> float:
        a, b = self.layout.link_ends[router.outputs[output]]
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def _swing_blades(self, dt: float) -> None:
        """Ease each switch blade towards its gate's output (a short, snappy swing)."""
        k = 1 - math.exp(-dt * 22)
        for router in self.game.routers:
            target = self._output_angle(router, router.gate)
            angle = self._blade.get(router.index)
            if angle is None:
                self._blade[router.index] = target
                continue
            diff = (target - angle + math.pi) % math.tau - math.pi
            self._blade[router.index] = target if abs(diff) < 1e-3 else angle + diff * k

    def _draw_switch(self, surface, router: Router) -> None:
        """The gate as a railway switch: a socket per output, and a blade that
        swings to the one in use. The game's one signature element."""
        cx, cy = self.layout.node[router.name]
        socket = lerp_color(PANEL_HI, TEXT_DIM, 0.35)
        for o in range(len(router.outputs)):
            ang = self._output_angle(router, o)
            ux, uy = math.cos(ang), math.sin(ang)
            self._thick_line(
                surface,
                (cx + ux * (ROUTER_RADIUS - 9), cy + uy * (ROUTER_RADIUS - 9)),
                (cx + ux * (ROUTER_RADIUS - 2), cy + uy * (ROUTER_RADIUS - 2)),
                4,
                socket if o != router.gate else lerp_color(PANEL_HI, ACCENT, 0.5),
            )
        ang = self._blade.get(router.index, self._output_angle(router, router.gate))
        ux, uy = math.cos(ang), math.sin(ang)
        pivot = (cx - ux * 8, cy - uy * 8)
        tip = (cx + ux * (ROUTER_RADIUS + 12), cy + uy * (ROUTER_RADIUS + 12))
        self._thick_line(surface, pivot, tip, 6, ACCENT)
        shapes.circle(surface, tip, 3, ACCENT)
        shapes.circle(surface, pivot, 5, ACCENT)
        shapes.circle(surface, pivot, 2, PANEL_HI)

    def _draw_router_body(self, surface, router: Router, now: float, hovered: bool) -> None:
        cfg = self.game.config
        c = self.layout.node[router.name]
        if hovered:
            shapes.glow(surface, c, ROUTER_RADIUS + 16, TEXT, 22)

        # purge readiness ring
        left = self.game.purge_cooldown_left(router.index)
        ring_r = ROUTER_RADIUS + 7
        if left == 0:
            shapes.ring(surface, c, ring_r, FIREWALL, 2)
        else:
            shapes.ring(surface, c, ring_r, PANEL_HI, 2)
            longest = cfg.purge_cooldown + (cfg.heat_max - cfg.hot_threshold + 1) / max(1, cfg.heat_decay)
            shapes.arc(surface, c, ring_r, lerp_color(PANEL_HI, FIREWALL, 0.55), 1 - left / longest, 2)

        # body, tinted by heat
        shapes.circle(surface, c, ROUTER_RADIUS, PANEL_HI)
        if router.heat > 0:
            shapes.glow(surface, c, ROUTER_RADIUS - 1, heat_color(router.heat, cfg.heat_max), int(30 + 110 * router.heat / cfg.heat_max))
        hot = router.heat >= cfg.hot_threshold
        edge = heat_color(router.heat, cfg.heat_max) if router.heat > 0 else lerp_color(PANEL_HI, ACCENT, 0.6)
        shapes.ring(surface, c, ROUTER_RADIUS, edge, 3 if hot else 2)

        self._draw_switch(surface, router)

    def _draw_router_labels(self, surface, router: Router) -> None:
        cfg = self.game.config
        x, y = self.layout.node[router.name]
        label = self.fonts.text(router.name, 15, TEXT, bold=True)
        key = self.fonts.text(f"key {router.index + 1}", 11, TEXT_FAINT)
        surface.blit(label, label.get_rect(center=(x, y + ROUTER_RADIUS + 20)))
        surface.blit(key, key.get_rect(center=(x, y + ROUTER_RADIUS + 35)))
        if router.heat >= cfg.hot_threshold:
            hot = self.fonts.text(f"HOT {router.heat}", 11, HOT, bold=True)
            box = hot.get_rect(center=(x, y - ROUTER_RADIUS - 18)).inflate(12, 4)
            shapes.rounded_rect(surface, box, PANEL, 7)
            shapes.rounded_rect(surface, box, HOT, 7, width=1)
            surface.blit(hot, hot.get_rect(center=box.center))

    def _draw_packets(self, surface, alpha: float, targeted: set[int] = frozenset()) -> None:
        t = _smooth(alpha)
        deadline = self.game.config.priority_deadline
        now_tick = self.game.tick
        yellow = PACKET_COLORS[PacketKind.PRIORITY]
        for packet, _, _ in self.game.packets_in_network():
            cur = self._cur.get(packet.pid)
            if cur is None:
                continue
            prev = self._prev.get(packet.pid, cur)
            pos = (prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t)
            if packet.pid in targeted:  # would be destroyed by the previewed purge
                shapes.glow(surface, pos, 13, FIREWALL, 90)
                shapes.ring(surface, pos, 13, FIREWALL, 2)
            late = False
            if packet.kind is PacketKind.PRIORITY:
                left = 1 - (now_tick - packet.spawn_tick + alpha) / deadline
                late = left < 0
                if not late:  # deadline ring: shrinks clockwise, turns red near the end
                    color = yellow if left > 0.33 else DANGER
                    shapes.arc(surface, pos, 13, lerp_color(BG, color, 0.85), left, 2)
            shapes.packet(surface, packet.kind, pos, PACKET_SIZE, late=late)

    def _card_frame(self, surface, rect: pygame.Rect, border: Color) -> None:
        shapes.rounded_rect(surface, rect, PANEL, 12)
        shapes.rounded_rect(surface, rect, border, 12, width=2)

    def _draw_server(self, surface, server: Server, now: float) -> None:
        rect = self.layout.cards[server.name]
        tick = self.game.tick
        crashed = server.is_crashed(tick)
        n, cap = len(server.buffer), server.capacity
        border = BORDER
        if not crashed and n >= cap - 3:
            border = WARNING
        if not crashed and n >= cap - 1:
            border = lerp_color(WARNING, DANGER, 0.5 + 0.5 * math.sin(now * 12))
        if crashed:
            border = DANGER
        self._card_frame(surface, rect, border)

        x, y = rect.left + 14, rect.top + 10
        title = self.fonts.text(server.name, 20, TEXT, bold=True)
        surface.blit(title, (x, y))
        tag = self.fonts.text(SERVER_TAGS[server.name], 11, TEXT_DIM, bold=True)
        surface.blit(tag, (x + title.get_width() + 8, y + 7))
        if crashed:
            status, color = "DOWN", DANGER
        elif n >= cap - 3:
            status, color = "NEAR FULL", WARNING  # said in words too, not only by the border
        else:
            status, color = "ONLINE", TEXT_DIM
        st = self.fonts.text(status, 11, color, bold=True)
        surface.blit(st, st.get_rect(topright=(rect.right - 14, y + 7)))
        shapes.circle(surface, (rect.right - 22 - st.get_width(), y + 14), 4, color)

        # buffer slots, showing what is inside
        slot_w, gap, top = 19, 3, rect.top + 44
        for i in range(cap):
            slot = pygame.Rect(x + i * (slot_w + gap), top, slot_w, 26)
            shapes.rounded_rect(surface, slot, CELL, 4)
            shapes.rounded_rect(surface, slot, CELL_EDGE, 4, width=1)
            if i < n:
                shapes.packet(surface, server.buffer[i].kind, slot.center, 10)

        # service progress and load
        bar = pygame.Rect(x, rect.top + 82, 150, 6)
        shapes.rounded_rect(surface, bar, CELL, 3)
        if n and not crashed:
            fill = bar.copy()
            fill.width = max(4, int(bar.width * server.progress / server.service_ticks))
            shapes.rounded_rect(surface, fill, ACCENT, 3)
        load = self.fonts.text(f"{n}/{cap}", 14, border if border != BORDER else TEXT, bold=True, mono=True)
        surface.blit(load, load.get_rect(topright=(rect.right - 14, rect.top + 76)))
        speed = self.fonts.text(f"{server.service_ticks} ticks per packet", 11, TEXT_FAINT)
        surface.blit(speed, (x, rect.top + 94))

        if crashed:
            shapes.translucent_rect(surface, rect, DANGER, 60, 12)
            left = (server.crashed_until - tick) * self.game.config.tick_seconds
            big = self.fonts.text(f"CRASHED  {left:0.1f}s", 18, TEXT, bold=True)
            box = big.get_rect(center=rect.center).inflate(20, 10)
            shapes.rounded_rect(surface, box, (60, 16, 24), 8)
            surface.blit(big, big.get_rect(center=box.center))

    def _draw_quarantine(self, surface, now: float) -> None:
        q = self.game.quarantine
        rect = self.layout.cards[q.name]
        full = q.is_full
        self._card_frame(surface, rect, DANGER if full else lerp_color(BORDER, FIREWALL, 0.35))
        x, y = rect.left + 14, rect.top + 10
        title = self.fonts.text("Q", 20, TEXT, bold=True)
        surface.blit(title, (x, y))
        tag = self.fonts.text("QUARANTINE", 11, TEXT_DIM, bold=True)
        surface.blit(tag, (x + title.get_width() + 8, y + 7))
        if full:
            st = self.fonts.text("FULL", 11, DANGER, bold=True)
            surface.blit(st, st.get_rect(topright=(rect.right - 14, y + 7)))

        slot_w, gap, top = 34, 3, rect.top + 44
        for i in range(q.capacity):
            slot = pygame.Rect(x + i * (slot_w + gap), top, slot_w, 26)
            shapes.rounded_rect(surface, slot, CELL, 4)
            shapes.rounded_rect(surface, slot, CELL_EDGE, 4, width=1)
            if i < len(q.buffer):
                shapes.packet(surface, q.buffer[i].kind, slot.center, 11)

        bar = pygame.Rect(x, rect.top + 82, 150, 6)
        shapes.rounded_rect(surface, bar, CELL, 3)
        if q.buffer:
            fill = bar.copy()
            fill.width = max(4, int(bar.width * q.progress / q.destroy_ticks))
            shapes.rounded_rect(surface, fill, FIREWALL, 3)
        load = self.fonts.text(f"{len(q.buffer)}/{q.capacity}", 14, DANGER if full else TEXT, bold=True, mono=True)
        surface.blit(load, load.get_rect(topright=(rect.right - 14, rect.top + 76)))
        info = self.fonts.text(f"destroys 1 every {q.destroy_ticks} ticks", 11, TEXT_FAINT)
        surface.blit(info, (x, rect.top + 94))

    # effects --------------------------------------------------------------------
    def _draw_effects(self, surface, now: float) -> None:
        alive = []
        for fx in self._effects:
            t = (now - fx.t0) / fx.duration
            if t >= 1:
                continue
            alive.append(fx)
            fade = 1 - t
            if fx.kind == "purge":
                c = self.layout.node[fx.target]
                radius = ROUTER_RADIUS + 6 + 46 * _smooth(t)
                shapes.glow(surface, c, radius, FIREWALL, int(70 * fade))
                shapes.ring(surface, c, radius, lerp_color(BG, FIREWALL, fade), 2)
                router = self.game.routers[topo.ROUTERS.index(fx.target)]
                for link_id in router.inputs:
                    a, b = self.layout.link_ends[link_id]
                    self._thick_line(surface, a, b, 6, lerp_color(BG, FIREWALL, 0.6 * fade))
            elif fx.kind == "toggle":
                c = self.layout.node[fx.target]
                shapes.ring(surface, c, ROUTER_RADIUS + 3 + 6 * t, lerp_color(BG, ACCENT, fade), 2)
            elif fx.kind == "deny":
                x, y = self.layout.node[fx.target]
                wobble = math.sin(t * 40) * 4 * fade
                shapes.ring(surface, (x + wobble, y), ROUTER_RADIUS + 7, lerp_color(BG, DANGER, fade), 3)
            elif fx.kind == "flash":
                if fx.target in self.layout.cards:
                    rect = self.layout.cards[fx.target]
                elif fx.target in self.layout.entries:
                    rect = self.layout.entries[fx.target]
                else:
                    continue
                shapes.translucent_rect(surface, rect.inflate(10, 10), fx.color, int(90 * fade), 14)
        self._effects = alive

        leak = (now - self._leak_t0) / 0.6
        if 0 <= leak < 1:
            self._vignette.set_alpha(int(255 * (1 - leak)))
            surface.blit(self._vignette, (0, 0))

    def _draw_card_pulses(self, surface, now: float) -> None:
        """A card's outline swells briefly when it receives a packet."""
        tick = self.game.tick
        for name, (color, t0) in list(self._pulses.items()):
            t = (now - t0) / 0.3
            if not 0 <= t < 1:
                del self._pulses[name]
                continue
            if name != topo.QUARANTINE and self.game.servers[topo.SERVERS.index(name)].is_crashed(tick):
                continue
            grow = round(8 * _smooth(t))
            rect = self.layout.cards[name].inflate(grow, grow)
            shapes.rounded_rect(surface, rect, lerp_color(BG, color, 0.8 * (1 - t)), 14, width=2)

    def _draw_particles(self, surface, now: float) -> None:
        alive = []
        for p in self._particles:
            t = now - p.t0
            if not 0 <= t < p.life:
                continue
            alive.append(p)
            k = (1 - math.exp(-PARTICLE_DRAG * t)) / PARTICLE_DRAG  # distance travelled under drag
            x, y = p.x + p.vx * k, p.y + p.vy * k
            fade = 1 - t / p.life
            r = p.size * (0.4 + 0.6 * fade) / 2
            a = p.spin * t
            pts = [(x + r * math.cos(a + i * math.tau / 3), y + r * math.sin(a + i * math.tau / 3)) for i in range(3)]
            shapes.polygon(surface, pts, lerp_color(BG, p.color, fade))
        self._particles = alive

    def _draw_popups(self, surface, now: float) -> None:
        alive = []
        for p in self._popups:
            t = (now - p.t0) / 0.9
            if t >= 1:
                continue
            alive.append(p)
            text = self.fonts.text(p.text, 16, p.color, bold=True).copy()
            text.set_alpha(int(255 * (1 - t * t)))
            surface.blit(text, text.get_rect(center=(p.pos[0], p.pos[1] - 26 * _smooth(t))))
        self._popups = alive[-40:]

    def _draw_banner(self, surface, now: float) -> None:
        if self._banner is None:
            return
        title, sub, color, t0, duration = self._banner
        t = now - t0
        if t > duration:
            self._banner = None
            return
        a = min(1.0, t / 0.2) * min(1.0, (duration - t) / 0.5)
        big = self.fonts.text(title, 44, color, bold=True).copy()
        big.set_alpha(int(255 * a))
        cx = (LAYER1_X + LAYER2_X) // 2
        surface.blit(big, big.get_rect(center=(cx, HUD_HEIGHT + 60)))
        if sub:
            small = self.fonts.text(sub, 16, TEXT_DIM).copy()
            small.set_alpha(int(255 * a))
            surface.blit(small, small.get_rect(center=(cx, HUD_HEIGHT + 94)))

    # HUD -----------------------------------------------------------------------------
    def _draw_hud(self, surface, now: float, paused: bool, speed: float) -> None:
        game, cfg = self.game, self.game.config
        pygame.draw.rect(surface, PANEL, pygame.Rect(0, 0, WIDTH, HUD_HEIGHT))
        pygame.draw.line(surface, BORDER, (0, HUD_HEIGHT - 1), (WIDTH, HUD_HEIGHT - 1))

        surface.blit(self.fonts.text("PACKET ROUTER", 18, TEXT, bold=True), (24, 12))
        surface.blit(self.fonts.text("CYBER DEFENSE", 11, ACCENT, bold=True), (25, 36))

        # wave and time
        wave_x = 380
        wave = self.fonts.text(f"WAVE {game.wave + 1}", 20, TEXT, bold=True)
        surface.blit(wave, (wave_x, 10))
        of = self.fonts.text(f"/ {cfg.n_waves}", 14, TEXT_DIM, bold=True)
        surface.blit(of, (wave_x + wave.get_width() + 6, 15))
        bar = pygame.Rect(wave_x, 42, 300, 6)
        shapes.rounded_rect(surface, bar, CELL, 3)
        rest = bar.copy()  # the breather at the end of the wave
        rest.width = round(bar.width * cfg.wave_rest_ticks / cfg.wave_ticks)
        rest.right = bar.right
        shapes.rounded_rect(surface, rest, lerp_color(CELL, ACCENT, 0.3), 3)
        progress = bar.copy()
        progress.width = max(3, int(bar.width * game.wave_tick / cfg.wave_ticks))
        shapes.rounded_rect(surface, progress, ACCENT, 3)
        clock = self.fonts.text(
            f"{_fmt_time(game.tick * cfg.tick_seconds)} / {_fmt_time(cfg.total_ticks * cfg.tick_seconds)}",
            13,
            TEXT_DIM,
            mono=True,
        )
        surface.blit(clock, clock.get_rect(bottomright=(bar.right, 36)))

        chip_x = bar.right + 22
        speed_text = f"x{speed:g}"
        chip = self.fonts.text(speed_text, 13, TEXT, bold=True, mono=True)
        box = chip.get_rect(topleft=(chip_x, 14)).inflate(14, 8)
        shapes.rounded_rect(surface, box, PANEL_HI, 8)
        surface.blit(chip, chip.get_rect(center=box.center))
        chips = []
        if paused and not game.done:
            chips.append(("PAUSED", TEXT))
        if self.sfx is not None and self.sfx.muted:
            chips.append(("MUTED", TEXT_DIM))
        if self.mode_label:
            chips.append((self.mode_label, ACCENT))
        for label, color in chips:
            pz = self.fonts.text(label, 13, color, bold=True)
            pbox = pz.get_rect(topleft=(box.right + 10, 14)).inflate(14, 8)
            shapes.rounded_rect(surface, pbox, PANEL_HI, 8)
            surface.blit(pz, pz.get_rect(center=pbox.center))
            box = pbox

        bursts = game.schedule.active_bursts(game.tick)
        upcoming = game.schedule.upcoming_bursts(game.tick, cfg.ddos_warning_ticks)
        if game.flushing:
            pulse = 0.5 + 0.5 * math.sin(now * 6)
            secs = max(0, cfg.total_ticks + cfg.final_flush_ticks - game.tick) * cfg.tick_seconds
            label = f"FINAL FLUSH: {game.red_in_network()} RED LEFT, {secs:0.1f}s"
            warn = self.fonts.text(label, 12, TEXT, bold=True)
            wbox = warn.get_rect(topleft=(chip_x, 42)).inflate(30, 6)
            wbox.top = 38
            shapes.rounded_rect(surface, wbox, lerp_color(PANEL_HI, FIREWALL, 0.3 + 0.2 * pulse), 8)
            shapes.packet(surface, PacketKind.MALICIOUS, (wbox.left + 12, wbox.centery), 9)
            surface.blit(warn, warn.get_rect(midleft=(wbox.left + 22, wbox.centery)))
        elif bursts or upcoming:
            if bursts:
                pulse = 0.5 + 0.5 * math.sin(now * 10)
                names = ", ".join(topo.ENTRIES[b.entry] for b in bursts)
                label, bg = f"DDoS BURST AT {names}", lerp_color(PANEL_HI, DANGER, 0.45 + 0.35 * pulse)
            else:
                pulse = 0.5 + 0.5 * math.sin(now * 6)
                names = ", ".join(topo.ENTRIES[b.entry] for b in upcoming)
                secs = (upcoming[0].start - game.tick) * cfg.tick_seconds
                label, bg = f"DDoS INCOMING AT {names} IN {secs:0.1f}s", lerp_color(PANEL_HI, WARNING, 0.2 + 0.2 * pulse)
            warn = self.fonts.text(label, 12, TEXT, bold=True)
            wbox = warn.get_rect(topleft=(chip_x, 42)).inflate(30, 6)
            wbox.top = 38
            shapes.rounded_rect(surface, wbox, bg, 8)
            shapes.packet(surface, PacketKind.MALICIOUS, (wbox.left + 12, wbox.centery), 9)
            surface.blit(warn, warn.get_rect(midleft=(wbox.left + 22, wbox.centery)))

        # score
        right = WIDTH - 24
        pips_area = 136  # fixed width, whatever the starting integrity
        step = pips_area / cfg.integrity
        pip_w = max(2, round(step * 0.72))
        integ_x = right - pips_area
        score_x = integ_x - 150
        surface.blit(self.fonts.text("SCORE", 11, TEXT_DIM, bold=True), (score_x, 10))
        surface.blit(self.fonts.text(f"{game.score}", 24, TEXT, bold=True, mono=True), (score_x, 24))

        # integrity pips
        surface.blit(self.fonts.text("INTEGRITY", 11, TEXT_DIM, bold=True), (integ_x, 10))
        level = game.integrity / cfg.integrity
        color = TEXT if level > 0.5 else (WARNING if level > 0.2 else DANGER)
        for i in range(cfg.integrity):
            pip = pygame.Rect(round(integ_x + i * step), 28, pip_w, 22)
            if i < game.integrity:
                shapes.rounded_rect(surface, pip, color, 3)
            else:
                shapes.rounded_rect(surface, pip, CELL_EDGE, 3, width=1)
        alive = []
        for i, t0 in self._pip_losses:  # a lost pip bursts outwards and fades
            t = (now - t0) / 0.7
            if not 0 <= t < 1 or i >= cfg.integrity:
                continue
            alive.append((i, t0))
            pip = pygame.Rect(round(integ_x + i * step), 28, pip_w, 22)
            grow = round(10 * _smooth(t))
            shapes.translucent_rect(surface, pip.inflate(grow, grow), DANGER, int(230 * (1 - t)), 4)
        self._pip_losses = alive

    def _draw_footer(self, surface) -> None:
        pygame.draw.line(surface, BORDER, (0, FOOTER_TOP), (WIDTH, FOOTER_TOP))
        y = FOOTER_TOP + 18
        x = 24
        for kind in PacketKind:
            shapes.packet(surface, kind, (x + 7, y), 12)
            label = self.fonts.text(PACKET_NAMES[kind], 13, TEXT_DIM)
            surface.blit(label, label.get_rect(midleft=(x + 20, y)))
            x += 34 + label.get_width()
        shapes.packet(surface, PacketKind.PRIORITY, (x + 7, y), 12, late=True)
        late = self.fonts.text("Late", 13, TEXT_DIM)
        surface.blit(late, late.get_rect(midleft=(x + 20, y)))

        hints = "Click a link: route there     Click a router / 1-6: next output     Right-click / Shift+1-6: purge     Space: pause     H: help"
        text = self.fonts.text(hints, 12, TEXT_FAINT)
        surface.blit(text, text.get_rect(midright=(WIDTH - 24, y)))

    def _draw_select_tag(self, surface, router_index: int, output: int) -> None:
        """Label next to a hovered output link: where a click would point the gate."""
        router = self.game.routers[router_index]
        a, b = self.layout.link_ends[router.outputs[output]]
        target = router.targets[output]
        current = router.gate == output
        text = f"{router.name}  →  {target}" + ("   (current)" if current else "   click to route here")
        label = self.fonts.text(text, 13, TEXT_DIM if current else TEXT, bold=True)
        mid = (a[0] + (b[0] - a[0]) * 0.35, a[1] + (b[1] - a[1]) * 0.35)
        box = label.get_rect(midbottom=(mid[0], mid[1] - 16)).inflate(20, 10)
        box.clamp_ip(pygame.Rect(8, HUD_HEIGHT + 4, WIDTH - 16, FOOTER_TOP - HUD_HEIGHT - 8))
        shapes.rounded_rect(surface, box, PANEL, 8)
        shapes.rounded_rect(surface, box, lerp_color(PANEL, ACCENT, 0.6), 8, width=1)
        surface.blit(label, label.get_rect(center=box.center))

    def _draw_tooltip(self, surface, router: Router) -> None:
        game = self.game
        x, y = self.layout.node[router.name]
        nxt = router.targets[(router.gate + 1) % len(router.targets)]
        left = game.purge_cooldown_left(router.index)
        if left == 0:
            reds = len(self._purge_zone_reds(router))
            heats = ", ".join(topo.NEIGHBOURS[router.name])
            purge = f"Right-click: purge {reds} red, heats {heats}"
        else:
            purge = f"Right-click: purge (too hot, ready in {left * game.config.tick_seconds:0.1f}s)"
        lines = [
            (f"{router.name}  →  {router.target}", TEXT, True),
            (f"Left-click: next output ({nxt}), or click any link", TEXT_DIM, False),
            (purge, FIREWALL if left == 0 else TEXT_DIM, False),
        ]
        if router.heat:
            hot = " (hot: cannot purge)" if game.is_hot(router.index) else ""
            lines.append((f"Heat {router.heat}{hot}", HOT, False))
        surfaces = [self.fonts.text(t, 13, c, bold=b) for t, c, b in lines]
        w = max(s.get_width() for s in surfaces) + 24
        h = sum(s.get_height() + 2 for s in surfaces) + 16
        box = pygame.Rect(0, 0, w, h)
        box.midbottom = (x, y - ROUTER_RADIUS - 34)
        box.clamp_ip(pygame.Rect(8, HUD_HEIGHT + 4, WIDTH - 16, FOOTER_TOP - HUD_HEIGHT - 8))
        shapes.rounded_rect(surface, box, PANEL, 8)
        shapes.rounded_rect(surface, box, BORDER, 8, width=1)
        ty = box.top + 8
        for s in surfaces:
            surface.blit(s, (box.left + 12, ty))
            ty += s.get_height() + 2

    # overlays ------------------------------------------------------------------------
    def _overlay_panel(self, surface, w: int, h: int) -> pygame.Rect:
        shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        shade.fill((*BG, 190))
        surface.blit(shade, (0, 0))
        box = pygame.Rect(0, 0, w, h)
        box.center = (WIDTH // 2, HEIGHT // 2)
        shapes.rounded_rect(surface, box, PANEL, 16)
        shapes.rounded_rect(surface, box, BORDER, 16, width=2)
        return box

    def _draw_end(self, surface) -> None:
        game = self.game
        box = self._overlay_panel(surface, 560, 380)
        won = game.outcome is Outcome.WON
        title = "NETWORK SECURED" if won else "NETWORK BREACHED"
        sub = (
            f"You survived all {game.config.n_waves} waves"
            if won
            else f"Integrity reached 0 in wave {game.wave + 1}"
        )
        t = self.fonts.text(title, 32, ACCENT if won else DANGER, bold=True)
        surface.blit(t, t.get_rect(center=(box.centerx, box.top + 52)))
        s = self.fonts.text(sub, 15, TEXT_DIM)
        surface.blit(s, s.get_rect(center=(box.centerx, box.top + 88)))

        c = game.counts
        valid = game.spawned[PacketKind.NORMAL] + game.spawned[PacketKind.PRIORITY]
        delivered = c[EventKind.DELIVERED] + c[EventKind.PRIORITY_ON_TIME] + c[EventKind.PRIORITY_LATE]
        yellow = c[EventKind.PRIORITY_ON_TIME] + c[EventKind.PRIORITY_LATE]
        blocked = c[EventKind.QUARANTINED] + c[EventKind.PURGED]
        red = blocked + c[EventKind.LEAKED]
        rows = [
            ("Score", f"{game.score}"),
            ("Valid packets delivered", f"{delivered} / {valid}" + (f"  ({100 * delivered / valid:.0f}%)" if valid else "")),
            ("Priority on time", f"{c[EventKind.PRIORITY_ON_TIME]} / {yellow}"),
            ("Red packets blocked", f"{blocked} / {red}" + (f"  ({100 * blocked / red:.0f}%)" if red else "")),
            ("Quarantined / purged", f"{c[EventKind.QUARANTINED]} / {c[EventKind.PURGED]}"),
            ("Server crashes", f"{c[EventKind.SERVER_CRASH]}"),
            ("Purges fired", f"{c[EventKind.PURGE]}"),
        ]
        y = box.top + 134
        for label, value in rows:
            lab = self.fonts.text(label, 14, TEXT_DIM)
            surface.blit(lab, lab.get_rect(midleft=(box.left + 56, y)))
            v = self.fonts.text(value, 14, TEXT, bold=True, mono=True)
            surface.blit(v, v.get_rect(midright=(box.right - 56, y)))
            y += 27
        hint = self.fonts.text(self.end_hint, 13, TEXT_FAINT)
        surface.blit(hint, hint.get_rect(center=(box.centerx, box.bottom - 30)))

    def draw_help(self, surface, quick: bool = False) -> None:
        """The how-to-play panel (``quick``: the short version shown before a first game)."""
        if quick:
            self._draw_quick_start(surface)
        else:
            self._draw_help(surface)

    def _draw_packet_goals(self, surface, box: pygame.Rect, y: int) -> int:
        cfg = self.game.config
        goals = [
            (PacketKind.NORMAL, "Deliver to any working server", "+1"),
            (PacketKind.PRIORITY, f"Deliver within {cfg.priority_deadline * cfg.tick_seconds:g} s: the ring shows time left, hollow = late", "+3 / +1"),
            (PacketKind.MALICIOUS, "Keep away from servers: send to Q or purge", "+1  /  −5 and −1 integrity"),
        ]
        for kind, text, pts in goals:
            cy = y + 10
            shapes.packet(surface, kind, (box.left + 50, cy), 15)
            name = self.fonts.text(PACKET_NAMES[kind], 15, PACKET_COLORS[kind], bold=True)
            surface.blit(name, name.get_rect(midleft=(box.left + 70, cy)))
            desc = self.fonts.text(text, 14, TEXT)
            surface.blit(desc, desc.get_rect(midleft=(box.left + 160, cy)))
            p = self.fonts.text(pts, 14, TEXT_DIM, mono=True)
            surface.blit(p, p.get_rect(midright=(box.right - 40, cy)))
            y += 32
        return y

    def _draw_quick_start(self, surface) -> None:
        """Just enough to start: the goal, the packets and the one control of wave 1."""
        cfg = self.game.config
        box = self._overlay_panel(surface, 780, 350)
        t = self.fonts.text("Defend the network", 28, TEXT, bold=True)
        surface.blit(t, (box.left + 40, box.top + 30))
        lines = [
            "Packets enter on the left and travel through two layers of routers to the servers on the right.",
            f"Survive {cfg.n_waves} waves. Each red packet that gets through costs 1 integrity; at 0 the network falls.",
        ]
        y = box.top + 72
        for line in lines:
            surface.blit(self.fonts.text(line, 14, TEXT_DIM), (box.left + 40, y))
            y += 22
        y = self._draw_packet_goals(surface, box, y + 16)
        y += 12
        surface.blit(self.fonts.text("Click a link to route that router's packets along it.", 15, TEXT, bold=True), (box.left + 40, y))
        y += 26
        surface.blit(self.fonts.text("Each new rule is explained when its wave starts. H shows all the rules.", 14, TEXT_DIM), (box.left + 40, y))
        start = self.fonts.text(self.help_prompt, 16, ACCENT, bold=True)
        surface.blit(start, start.get_rect(center=(box.centerx, box.bottom - 34)))

    def _draw_help(self, surface) -> None:
        box = self._overlay_panel(surface, 780, 530)
        cfg = self.game.config
        t = self.fonts.text("Defend the network", 28, TEXT, bold=True)
        surface.blit(t, (box.left + 40, box.top + 30))
        sub = self.fonts.text(
            "Packets enter on the left and travel through two layers of routers to the servers on the right.",
            14,
            TEXT_DIM,
        )
        surface.blit(sub, (box.left + 40, box.top + 72))

        y = self._draw_packet_goals(surface, box, box.top + 112)

        y += 10
        rules = [
            ("Gates", "Each router sends every packet the way its gate points. Click a link to route along it."),
            ("Overheat", f"A full server ({cfg.server_buffer}/{cfg.server_buffer}) crashes for {cfg.crash_ticks * cfg.tick_seconds:g} s, wiping its buffer and costing 1 integrity."),
            ("Purge", "Right-click a router: destroys red packets inside it and on the links into it. Hover to preview."),
            ("Heat", "A purge heats the router and its neighbours. Hot routers cannot purge until they cool down."),
            ("DDoS", f"From wave {cfg.ddos_first_wave}, bursts of red hit one entry. Its box warns you {cfg.ddos_warning_ticks * cfg.tick_seconds:g} s ahead."),
            ("Quarantine", f"Only R4 and R6 lead to Q. It holds {cfg.quarantine_capacity} red packets; when full, red breaks through."),
            ("Goal", f"Survive {cfg.n_waves} waves. Every red packet that gets through costs 1 integrity; at 0 the network is lost."),
        ]
        for head, text in rules:
            surface.blit(self.fonts.text(head, 14, ACCENT, bold=True), (box.left + 40, y))
            surface.blit(self.fonts.text(text, 14, TEXT), (box.left + 150, y))
            y += 28

        y += 14
        controls = "Click a link: route there     Click a router / 1-6: next output     Right-click / Shift+1-6: purge     Space: pause     M: mute"
        surface.blit(self.fonts.text(controls, 13, TEXT_DIM), (box.left + 40, y))
        start = self.fonts.text(self.help_prompt, 16, ACCENT, bold=True)
        surface.blit(start, start.get_rect(center=(box.centerx, box.bottom - 34)))

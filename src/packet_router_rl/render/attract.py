"""Attract mode: a calm demo game that plays itself behind the menus.

The demo uses its own gentle config (light traffic, few red packets, no DDoS)
and a tiny routing script, so the network looks alive without crashes or leaks
flashing behind the menu. It never touches the player's game.
"""

from __future__ import annotations

import pygame

from ..game import Game, GameConfig, PacketKind
from ..game import topology as topo
from .renderer import Renderer

DEMO_CONFIG = GameConfig(
    integrity=1_000_000,  # never ends early
    spawn_rate_first=0.09,
    spawn_rate_last=0.09,
    mix_first=(0.75, 0.17, 0.08),
    mix_last=(0.75, 0.17, 0.08),
    ddos_first_wave=GameConfig().n_waves + 1,  # no bursts
)


def _point_at(game: Game, router: int, target: str) -> None:
    r = game.routers[router]
    for _ in range(len(r.targets)):
        if r.target == target:
            return
        game.toggle(router)


def _next_packet(game: Game, router_index: int):
    router = game.routers[router_index]
    if router.slot is not None:
        return router.slot
    for link_id in router.inputs:
        if game.links[link_id].cells[-1] is not None:
            return game.links[link_id].cells[-1]
    return None


def _demo_policy(game: Game) -> None:
    """Red to quarantine, everything else to the least loaded reachable server."""
    for name in topo.LAYER2:
        i = topo.ROUTERS.index(name)
        router = game.routers[i]
        if router.slot is not None and router.slot.kind is PacketKind.MALICIOUS:
            if topo.QUARANTINE in router.targets:
                _point_at(game, i, topo.QUARANTINE)
            elif game.can_purge(i):
                game.purge(i)
            continue
        servers = [t for t in router.targets if t != topo.QUARANTINE]
        best = min(
            servers,
            key=lambda s: len(game.servers[topo.SERVERS.index(s)].buffer) * game.servers[topo.SERVERS.index(s)].service_ticks,
        )
        _point_at(game, i, best)
    for name in topo.LAYER1:
        i = topo.ROUTERS.index(name)
        router = game.routers[i]
        loads = {t: sum(1 for link in game.routers[topo.ROUTERS.index(t)].inputs for _ in game.links[link].packets()) for t in router.targets}
        options = list(router.targets)
        nxt = _next_packet(game, i)
        if nxt is not None and nxt.kind is PacketKind.MALICIOUS:  # steer red to a router with a Q output
            options = [t for t in options if topo.QUARANTINE in topo.GATE_OUTPUTS[t]] or options
        _point_at(game, i, min(options, key=lambda t: loads[t]))


class AttractMode:
    def __init__(self, seed: int = 2026) -> None:
        self.seed = seed
        self.game = Game(DEMO_CONFIG, seed=seed)
        self.renderer = Renderer(self.game, sfx=None, shake=0.0)
        self._accumulator = 0.0
        self._warmed = False

    def _tick(self, now: float) -> None:
        if self.game.done:
            self.seed += 1
            self.game.reset(self.seed)
            self.renderer.attach(self.game)
        _demo_policy(self.game)
        self.renderer.on_tick(self.game.step(), now)

    def update(self, dt: float, now: float) -> None:
        if not self._warmed:  # start with a network already full of traffic
            self._warmed = True
            for _ in range(120):
                self._tick(now - 100.0)  # effects of the warm-up are long over
        self._accumulator += dt
        tick = DEMO_CONFIG.tick_seconds
        steps = 0
        while self._accumulator >= tick and steps < 4:
            self._tick(now)
            self._accumulator -= tick
            steps += 1
        self._accumulator = min(self._accumulator, tick)

    def draw(self, surface: pygame.Surface, now: float) -> None:
        alpha = min(1.0, self._accumulator / DEMO_CONFIG.tick_seconds)
        self.renderer.draw_world(surface, alpha, now)

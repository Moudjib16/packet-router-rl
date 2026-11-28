"""Shared helpers for building small, hand-made game situations."""

from __future__ import annotations

from packet_router_rl.game import Game, GameConfig, Packet, PacketKind, SpawnSchedule
from packet_router_rl.game import topology as topo

G, Y, R = PacketKind.NORMAL, PacketKind.PRIORITY, PacketKind.MALICIOUS
ROUTER = {name: i for i, name in enumerate(topo.ROUTERS)}
SERVER = {name: i for i, name in enumerate(topo.SERVERS)}


def schedule(spawns: dict[int, list[tuple[int, PacketKind]]], config: GameConfig) -> SpawnSchedule:
    """A schedule with the given spawns ({tick: [(entry, kind), ...]}) and no bursts."""
    ticks = tuple(tuple(spawns.get(t, ())) for t in range(config.total_ticks))
    return SpawnSchedule(spawns=ticks, bursts=())


def game_with(spawns=None, config: GameConfig | None = None) -> Game:
    config = config or GameConfig()
    return Game(config, seed=0, schedule=schedule(spawns or {}, config))


_pid = iter(range(10_000, 1_000_000))


def packet(kind: PacketKind, spawn_tick: int = 0) -> Packet:
    """A packet placed by hand (not counted in ``game.spawned``)."""
    return Packet(next(_pid), kind, spawn_tick, entry=0)


def link(game: Game, src: str, dst: str):
    return game.links[topo.LINK_INDEX[(src, dst)]]


def run(game: Game, ticks: int) -> list:
    events = []
    for _ in range(ticks):
        events.extend(game.step())
    return events

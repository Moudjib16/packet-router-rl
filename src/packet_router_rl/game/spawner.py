"""Traffic generation.

The whole game's traffic is drawn up front from a generator seeded per game.
Player actions never touch this generator, so a seed gives the same traffic to
every player and agent, which keeps comparisons between agents fair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GameConfig
from .entities import PacketKind
from .topology import ENTRIES

Spawn = tuple[int, PacketKind]  # (entry index, packet kind)


@dataclass(frozen=True)
class Burst:
    """A DDoS burst: ``length`` red packets in a row from one entry."""

    wave: int  # 0-based
    entry: int
    start: int  # first tick
    length: int

    @property
    def end(self) -> int:
        """First tick after the burst."""
        return self.start + self.length

    def covers(self, tick: int) -> bool:
        return self.start <= tick < self.end


@dataclass(frozen=True)
class SpawnSchedule:
    spawns: tuple[tuple[Spawn, ...], ...]  # spawns[tick] -> spawns on that tick
    bursts: tuple[Burst, ...]

    def __len__(self) -> int:
        return len(self.spawns)

    def at(self, tick: int) -> tuple[Spawn, ...]:
        return self.spawns[tick] if 0 <= tick < len(self.spawns) else ()

    def active_bursts(self, tick: int) -> list[Burst]:
        return [b for b in self.bursts if b.covers(tick)]

    def upcoming_bursts(self, tick: int, horizon: int) -> list[Burst]:
        """Bursts starting within the next ``horizon`` ticks (not yet started)."""
        return [b for b in self.bursts if 0 < b.start - tick <= horizon]

    def count(self, kind: PacketKind | None = None) -> int:
        return sum(1 for tick in self.spawns for _, k in tick if kind is None or k == kind)


def build_schedule(config: GameConfig, seed: int | None) -> SpawnSchedule:
    """Draw every spawn of a game from ``seed``."""
    rng = np.random.default_rng(seed)
    n_ticks, n_entries = config.total_ticks, len(ENTRIES)

    # Fixed number of draws, whatever happens in the game.
    u_spawn = rng.random((n_ticks, n_entries))
    u_kind = rng.random((n_ticks, n_entries))

    waves = np.minimum(np.arange(n_ticks) // config.wave_ticks, config.n_waves - 1)
    rate = np.array([config.spawn_rate(w) for w in range(config.n_waves)])[waves]
    mixes = np.array([config.mix(w) for w in range(config.n_waves)])[waves]
    green_cut = mixes[:, 0:1]
    yellow_cut = green_cut + mixes[:, 1:2]

    kinds = np.full((n_ticks, n_entries), -1, dtype=np.int8)
    resting = np.arange(n_ticks) % config.wave_ticks >= config.wave_ticks - config.wave_rest_ticks
    spawned = (u_spawn < rate[:, None]) & ~resting[:, None]
    kinds[spawned] = np.where(
        u_kind < green_cut,
        PacketKind.NORMAL,
        np.where(u_kind < yellow_cut, PacketKind.PRIORITY, PacketKind.MALICIOUS),
    )[spawned]

    bursts = _draw_bursts(config, rng)
    for burst in bursts:
        kinds[burst.start : burst.end, burst.entry] = PacketKind.MALICIOUS

    spawns = tuple(
        tuple((e, PacketKind(int(k))) for e, k in enumerate(row) if k >= 0) for row in kinds
    )
    return SpawnSchedule(spawns=spawns, bursts=tuple(bursts))


def _draw_bursts(config: GameConfig, rng: np.random.Generator) -> list[Burst]:
    bursts: list[Burst] = []
    length = config.ddos_burst_length
    n_entries = len(ENTRIES)
    for wave in range(config.n_waves):
        n = config.ddos_bursts(wave)
        if n == 0:
            continue
        # Different entries while possible, so bursts in a wave never merge.
        entries = rng.choice(n_entries, size=n, replace=n > n_entries)
        first = wave * config.wave_ticks
        last = max(first, (wave + 1) * config.wave_ticks - config.wave_rest_ticks - length)
        starts = rng.integers(first, last + 1, size=n)
        bursts.extend(
            Burst(wave=wave, entry=int(e), start=int(s), length=length)
            for e, s in zip(entries, starts)
        )
    bursts.sort(key=lambda b: (b.start, b.entry))
    return bursts

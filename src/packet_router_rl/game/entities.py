"""Game objects: packets, links, routers, servers and the quarantine."""

from __future__ import annotations

from enum import IntEnum


class PacketKind(IntEnum):
    NORMAL = 0  # green square: deliver to any working server
    PRIORITY = 1  # yellow diamond: deliver before the deadline
    MALICIOUS = 2  # red triangle: keep away from servers

    @property
    def is_valid(self) -> bool:
        """Green and yellow packets are valid traffic; red is malicious."""
        return self is not PacketKind.MALICIOUS


class Packet:
    __slots__ = ("pid", "kind", "spawn_tick", "entry")

    def __init__(self, pid: int, kind: PacketKind, spawn_tick: int, entry: int) -> None:
        self.pid = pid
        self.kind = kind
        self.spawn_tick = spawn_tick
        self.entry = entry

    def __repr__(self) -> str:
        return f"Packet({self.pid}, {self.kind.name}, t={self.spawn_tick}, E{self.entry + 1})"

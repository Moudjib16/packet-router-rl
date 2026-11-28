"""Game objects: packets, links, routers, servers and the quarantine."""

from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import Iterator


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


class Link:
    """A one-way conveyor of cells. Cell 0 touches ``src``, the last cell touches ``dst``."""

    __slots__ = ("index", "src", "dst", "cells")

    def __init__(self, index: int, src: str, dst: str, length: int) -> None:
        self.index = index
        self.src = src
        self.dst = dst
        self.cells: list[Packet | None] = [None] * length

    def advance(self) -> None:
        """Move every packet one cell forward if the next cell is free.

        Cells are visited from the far end, so a whole queue moves together.
        The packet in the last cell only leaves when ``dst`` takes it.
        """
        cells = self.cells
        for i in range(len(cells) - 2, -1, -1):
            if cells[i] is not None and cells[i + 1] is None:
                cells[i + 1] = cells[i]
                cells[i] = None

    def packets(self) -> Iterator[Packet]:
        return (p for p in self.cells if p is not None)

    def __repr__(self) -> str:
        return f"Link({self.src}->{self.dst}, {self.cells})"


class Router:
    __slots__ = (
        "index",
        "name",
        "targets",
        "outputs",
        "inputs",
        "gate",
        "slot",
        "heat",
        "purge_ready_at",
        "next_forward_at",
        "next_input",
    )

    def __init__(
        self,
        index: int,
        name: str,
        targets: tuple[str, ...],
        outputs: tuple[int, ...],
        inputs: tuple[int, ...],
    ) -> None:
        self.index = index
        self.name = name
        self.targets = targets  # node behind each gate position
        self.outputs = outputs  # link behind each gate position
        self.inputs = inputs
        self.gate = 0
        self.slot: Packet | None = None  # a router holds one packet at a time
        self.heat = 0
        self.purge_ready_at = 0  # first tick a purge is allowed
        self.next_forward_at = 0  # first tick the router may forward again
        self.next_input = 0  # round-robin pointer over ``inputs``

    @property
    def target(self) -> str:
        """Node the gate currently points at."""
        return self.targets[self.gate]

    @property
    def output_link(self) -> int:
        return self.outputs[self.gate]


class Server:
    __slots__ = ("index", "name", "service_ticks", "capacity", "buffer", "progress", "crashed_until")

    def __init__(self, index: int, name: str, service_ticks: int, capacity: int) -> None:
        self.index = index
        self.name = name
        self.service_ticks = service_ticks
        self.capacity = capacity
        self.buffer: deque[Packet] = deque()
        self.progress = 0  # ticks spent on the packet at the front
        self.crashed_until = 0  # crashed while tick < crashed_until

    def is_crashed(self, tick: int) -> bool:
        return tick < self.crashed_until


class Quarantine:
    __slots__ = ("name", "capacity", "destroy_ticks", "buffer", "progress")

    def __init__(self, capacity: int, destroy_ticks: int) -> None:
        self.name = "Q"
        self.capacity = capacity
        self.destroy_ticks = destroy_ticks
        self.buffer: deque[Packet] = deque()
        self.progress = 0

    @property
    def is_full(self) -> bool:
        return len(self.buffer) >= self.capacity

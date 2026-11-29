"""Events produced by the engine. Scoring, rewards and visual effects all read them."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .entities import PacketKind


class EventKind(IntEnum):
    # packet outcomes (each packet gets at most one)
    DELIVERED = 0  # green packet processed by a server
    QUARANTINED = 1  # red packet stored in Q
    PURGED = 2  # red packet destroyed by a purge
    LEAKED = 3  # red packet reached a server, breached a full Q or overflowed an entry (-1 integrity)
    LOST = 4  # green packet lost (see LossReason)
    # other events
    SERVER_CRASH = 5
    SERVER_RECOVERED = 6
    TOGGLE = 7
    PURGE = 8
    WAVE_START = 9
    DDOS_BURST = 10


# Events that end a packet's life (or, for LEAKED/QUARANTINED, settle its score).
OUTCOME_EVENTS = frozenset(
    {
        EventKind.DELIVERED,
        EventKind.QUARANTINED,
        EventKind.PURGED,
        EventKind.LEAKED,
        EventKind.LOST,
    }
)


class LossReason(IntEnum):
    SENT_TO_QUARANTINE = 0
    SERVER_DOWN = 1  # arrived at a crashed server
    CRASH_WIPE = 2  # was in the buffer when the server crashed
    ENTRY_FULL = 3  # spawned on a full entry link


@dataclass(frozen=True, slots=True)
class Event:
    kind: EventKind
    tick: int
    node: str  # where it happened: "E2", "R4", "S1", "Q", or "" for global events
    points: int = 0
    packet: PacketKind | None = None
    reason: LossReason | None = None
    pid: int = -1

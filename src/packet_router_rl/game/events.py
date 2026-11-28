"""Events produced by the engine. Scoring, rewards and visual effects all read them."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .entities import PacketKind


class EventKind(IntEnum):
    # packet outcomes (each packet gets at most one)
    DELIVERED = 0  # green packet processed by a server
    PRIORITY_ON_TIME = 1  # yellow packet processed before its deadline
    PRIORITY_LATE = 2  # yellow packet processed after its deadline
    QUARANTINED = 3  # red packet stored in Q
    PURGED = 4  # red packet destroyed by a purge
    LEAKED = 5  # red packet reached a server or breached a full Q (-1 integrity)
    LOST = 6  # green/yellow packet lost (see LossReason)
    DROPPED = 7  # red packet could not enter a full entry link (no points)
    # other events
    SERVER_CRASH = 8
    SERVER_RECOVERED = 9
    TOGGLE = 10
    PURGE = 11
    WAVE_START = 12
    DDOS_BURST = 13


# Events that end a packet's life (or, for LEAKED/QUARANTINED, settle its score).
OUTCOME_EVENTS = frozenset(
    {
        EventKind.DELIVERED,
        EventKind.PRIORITY_ON_TIME,
        EventKind.PRIORITY_LATE,
        EventKind.QUARANTINED,
        EventKind.PURGED,
        EventKind.LEAKED,
        EventKind.LOST,
        EventKind.DROPPED,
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

"""Headless game engine for Packet Router: Cyber Defense (no pygame here)."""

from .actions import ACTIONS, N_ACTIONS, NOOP, action_index, apply_index, describe, valid_actions
from .config import DEFAULT_CONFIG, GameConfig, ScoreTable
from .engine import Action, ActionKind, Game, Outcome
from .entities import Packet, PacketKind
from .events import Event, EventKind, LossReason
from .spawner import Burst, SpawnSchedule, build_schedule

__all__ = [
    "ACTIONS",
    "DEFAULT_CONFIG",
    "N_ACTIONS",
    "NOOP",
    "Action",
    "ActionKind",
    "Burst",
    "Event",
    "EventKind",
    "Game",
    "GameConfig",
    "LossReason",
    "Outcome",
    "Packet",
    "PacketKind",
    "ScoreTable",
    "SpawnSchedule",
    "action_index",
    "apply_index",
    "build_schedule",
    "describe",
    "valid_actions",
]

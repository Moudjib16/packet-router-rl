"""The discrete action set, shared by human play and the RL environment.

21 actions, so that every decision costs exactly one action:

    0        do nothing
    1..14    point a router's gate straight at one of its outputs
             (R1, R2, R3 and R5: 2 outputs each; R4 and R6: 3 outputs each)
    15..20   purge at R1..R6

The environment exposes ``Discrete(N_ACTIONS)`` and ``valid_actions(game)`` as its
action mask; ``play.py`` maps mouse clicks to the same actions.
"""

from __future__ import annotations

from . import topology as topo
from .engine import Action, ActionKind, Game

NOOP = 0

ACTIONS: tuple[Action | None, ...] = (
    (None,)
    + tuple(
        Action.select(r, o)
        for r, name in enumerate(topo.ROUTERS)
        for o in range(len(topo.GATE_OUTPUTS[name]))
    )
    + tuple(Action.purge(r) for r in range(len(topo.ROUTERS)))
)
N_ACTIONS = len(ACTIONS)

_INDEX = {action: i for i, action in enumerate(ACTIONS) if action is not None}


def action_index(action: Action) -> int:
    """Index of a SELECT or PURGE action in ``ACTIONS``."""
    return _INDEX[action]


def describe(index: int) -> str:
    """Readable name of an action, e.g. ``"R4 -> Q"`` or ``"purge R2"``."""
    action = ACTIONS[index]
    if action is None:
        return "no-op"
    name = topo.ROUTERS[action.router]
    if action.kind is ActionKind.SELECT:
        return f"{name} -> {topo.GATE_OUTPUTS[name][action.output]}"
    return f"purge {name}"


def apply_index(game: Game, index: int) -> bool:
    """Apply action ``index``; returns False if it had no effect (no-op included)."""
    action = ACTIONS[index]
    return False if action is None else game.apply(action)


def valid_actions(game: Game) -> list[bool]:
    """Action mask: no-op is always allowed; selecting the output a gate already
    points at, or purging with a hot router, is not."""
    mask = [True]
    for action in ACTIONS[1:]:
        if game.done:
            mask.append(False)
        elif action.kind is ActionKind.SELECT:
            mask.append(game.routers[action.router].gate != action.output)
        else:
            mask.append(game.can_purge(action.router))
    return mask

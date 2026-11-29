"""Direct gate selection and the shared 22-action table."""

import pytest

from helpers import ROUTER, game_with
from packet_router_rl.game import (
    ACTIONS,
    N_ACTIONS,
    NOOP,
    Action,
    ActionKind,
    EventKind,
    action_index,
    apply_index,
    describe,
    valid_actions,
)
from packet_router_rl.game import topology as topo


def test_select_points_a_gate_in_one_action():
    game = game_with()
    r4 = game.routers[ROUTER["R4"]]
    assert r4.target == "S1"
    assert game.select(r4.index, 2)  # S1 -> Q directly: two toggles before
    assert r4.target == "Q"
    assert game.pending_events[-1].kind is EventKind.TOGGLE
    assert not game.select(r4.index, 2)  # already there: no effect, no event
    assert len(game.pending_events) == 1
    with pytest.raises(ValueError):
        game.select(r4.index, 3)
    assert game.apply(Action.select(r4.index, 0)) and r4.target == "S1"


def test_action_table_covers_every_output_and_purge_once():
    assert N_ACTIONS == 22 and ACTIONS[NOOP] is None
    selects = [a for a in ACTIONS[1:] if a.kind is ActionKind.SELECT]
    purges = [a for a in ACTIONS[1:] if a.kind is ActionKind.PURGE]
    assert len(selects) == sum(len(o) for o in topo.GATE_OUTPUTS.values()) == 15
    assert sorted(a.router for a in purges) == list(range(6))
    assert {(topo.ROUTERS[a.router], topo.GATE_OUTPUTS[topo.ROUTERS[a.router]][a.output]) for a in selects} == {
        (r, t) for r, outs in topo.GATE_OUTPUTS.items() for t in outs
    }
    for i, action in enumerate(ACTIONS[1:], start=1):
        assert action_index(action) == i
    assert describe(0) == "no-op" and describe(9) == "R4 -> Q" and describe(21) == "purge R6"


def test_mask_hides_current_outputs_and_recharging_purges():
    game = game_with()
    mask = valid_actions(game)
    assert len(mask) == N_ACTIONS and mask[NOOP]
    current = {action_index(Action.select(r.index, r.gate)) for r in game.routers}
    assert all(not mask[i] for i in current)
    assert sum(mask) == N_ACTIONS - len(current)

    purge_r2 = action_index(Action.purge(ROUTER["R2"]))
    assert apply_index(game, purge_r2)
    assert not valid_actions(game)[purge_r2]
    assert not apply_index(game, NOOP)
    to_q = action_index(Action.select(ROUTER["R5"], 2))
    assert apply_index(game, to_q) and not valid_actions(game)[to_q]

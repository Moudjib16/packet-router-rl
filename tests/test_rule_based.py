"""The rule-based baseline: always a valid action, deterministic, clearly better than idle or random play."""

import statistics

import numpy as np

from helpers import R, ROUTER, game_with, link, packet
from packet_router_rl.agents import RuleBasedAgent
from packet_router_rl.env import RouterEnv
from packet_router_rl.game import NOOP, Action, ActionKind, ACTIONS, action_index, valid_actions


def _play(env, policy, seed):
    env.reset(options={"game_seed": seed})
    done = False
    while not done:
        action = policy(env)
        assert env.action_masks()[action], "the agent chose a masked action"
        _, _, done, _, info = env.step(action)
    return info


def test_rule_agent_beats_idle_and_random_play():
    env, agent = RouterEnv(), RuleBasedAgent()
    rng = np.random.default_rng(0)
    rule = [_play(env, lambda e: agent.act(e.game), s)["wave"] for s in range(6)]
    idle = [_play(env, lambda e: NOOP, s)["wave"] for s in range(6)]
    rand = [_play(env, lambda e: int(rng.choice(np.flatnonzero(e.action_masks()))), s)["wave"] for s in range(6)]
    assert statistics.fmean(rule) > statistics.fmean(idle) + 2
    assert statistics.fmean(rule) > statistics.fmean(rand) + 2


def test_rule_agent_is_deterministic():
    a = _play(RouterEnv(), lambda e, ag=RuleBasedAgent(): ag.act(e.game), 3)
    b = _play(RouterEnv(), lambda e, ag=RuleBasedAgent(): ag.act(e.game), 3)
    assert a == b


def test_red_packet_at_r4_goes_to_quarantine():
    game = game_with()
    r4 = ROUTER["R4"]
    game.routers[r4].slot = packet(R)
    action = RuleBasedAgent().act(game)
    assert ACTIONS[action] == Action.select(r4, 2)  # R4 -> Q
    assert valid_actions(game)[action]


def test_crowded_zone_is_purged():
    game = game_with()
    link(game, "R1", "R4").cells[:] = [packet(R), packet(R), packet(R), None]
    action = RuleBasedAgent().act(game)
    assert ACTIONS[action].kind is ActionKind.PURGE
    assert action == action_index(Action.purge(ROUTER["R4"]))


def test_ablation_switches_remove_one_ability_each():
    import pytest as _pytest

    with _pytest.raises(ValueError):
        RuleBasedAgent(server_choice="random")
    game = game_with()
    link(game, "R1", "R4").cells[:] = [packet(R), packet(R), packet(R), None]
    assert ACTIONS[RuleBasedAgent(use_purge=False).act(game)] is None or ACTIONS[
        RuleBasedAgent(use_purge=False).act(game)
    ].kind is not ActionKind.PURGE
    game = game_with()
    game.routers[ROUTER["R4"]].slot = packet(R)
    assert RuleBasedAgent(use_quarantine=False).act(game) != action_index(Action.select(ROUTER["R4"], 2))

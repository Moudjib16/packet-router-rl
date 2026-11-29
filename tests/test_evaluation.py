"""Evaluation: rows, summaries and statistics."""

import pandas as pd

from packet_router_rl.env import RouterEnv
from packet_router_rl.utils.evaluation import METRICS, RandomAgent, RuleAgent, compare, evaluate, play_game, summarize


def test_a_game_gives_every_metric():
    row = play_game(RouterEnv(), RuleAgent(), seed=0)
    for metric in METRICS:
        assert metric in row
    assert row["agent"] == "rule" and row["seed"] == 0
    assert 0 <= row["delivery_rate"] <= 1 and 0 <= row["red_block_rate"] <= 1
    assert row["waves_survived"] <= 10


def test_integrity_loss_is_split_by_wave():
    for seed in range(4):
        row = play_game(RouterEnv(), RandomAgent(seed), seed=seed)
        lost = [row[f"lost_w{w}"] for w in range(1, 11)]
        assert sum(lost) == 10 - row["integrity_left"]
        assert all(n == 0 for n in lost[row["waves_survived"] + 1:])  # nothing after the game ended


def test_agents_face_identical_games_and_results_repeat():
    a = evaluate("rule", range(3), workers=1)
    b = evaluate("rule", range(3), workers=1)
    pd.testing.assert_frame_equal(a.drop(columns="ms_per_step"), b.drop(columns="ms_per_step"))


def test_summary_and_mann_whitney():
    rows = pd.concat([evaluate("rule", range(4), workers=1), evaluate("random", range(4), workers=1)])
    summary = summarize(rows)
    assert list(summary["agent"]) == ["rule", "random"] and (summary["games"] == 4).all()
    stats = compare(rows, "rule", "random")
    assert 0 <= stats["p_value"] <= 1 and stats["rank_biserial"] > 0  # the rule agent scores higher


def test_random_agent_only_picks_valid_actions():
    env, agent = RouterEnv(), RandomAgent(1)
    env.reset(options={"game_seed": 0})
    for _ in range(50):
        action = agent.act(env)
        assert env.action_masks()[action]
        env.step(action)

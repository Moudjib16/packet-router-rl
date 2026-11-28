from packet_router_rl.game import Outcome
from packet_router_rl.game.headless import RandomPolicy, evaluate, idle_policy, main, run_episode, summarize


def test_idle_play_loses():
    game = run_episode(idle_policy, seed=0)
    assert game.outcome is Outcome.LOST
    summary = summarize(game)
    assert summary["integrity"] == 0 and summary["red_leaked"] >= 10
    assert summary["toggles"] == 0 and summary["purges"] == 0


def test_random_policy_is_reproducible():
    a = evaluate(lambda seed: RandomPolicy(seed), seeds=[3, 4])
    b = evaluate(lambda seed: RandomPolicy(seed), seeds=[3, 4])
    assert a == b
    assert [row["seed"] for row in a] == [3, 4]
    assert all(0.0 <= row["delivery_rate"] <= 1.0 for row in a)


def test_cli_prints_a_report(capsys):
    main(["--policy", "idle", "--episodes", "2"])
    out = capsys.readouterr().out
    assert "policy=idle" in out and "mean" in out

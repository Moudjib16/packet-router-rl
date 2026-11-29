"""observe.py plays a game with the same dynamics as the environment."""

import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

import observe  # noqa: E402
from packet_router_rl.agents import RuleBasedAgent  # noqa: E402
from packet_router_rl.env import RouterEnv  # noqa: E402


def test_observer_matches_the_environment():
    args = observe.parse_args(["--agent", "rule", "--seed", "4", "--mute"])
    obs = observe.Observer(args)
    try:
        while not obs.env.game.done:
            obs.advance(0.5, 0.0)
        watched = obs.env.game
        env, agent = RouterEnv(), RuleBasedAgent()
        env.reset(options={"game_seed": 4})
        done = False
        while not done:
            _, _, done, _, _ = env.step(agent.act(env.game))
        assert (watched.score, watched.integrity, watched.tick) == (env.game.score, env.game.integrity, env.game.tick)
        assert obs.renderer.mode_label.startswith("RULE:")
    finally:
        pygame.quit()


def test_observe_runs_a_few_frames_and_saves_a_shot(tmp_path):
    shot = tmp_path / "frame.png"
    observe.main(["--agent", "rule", "--frames", "30", "--shot", str(shot), "--speed", "8", "--mute"])
    assert shot.exists() and shot.stat().st_size > 0

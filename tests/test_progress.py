"""tools/progress.py reads a run's logs and reports how far it is."""

import json
import shutil
import sys

import numpy as np

sys.path.insert(0, "tools")
import progress  # noqa: E402


def test_progress_reports_steps_games_and_validation():
    run = "pytest_progress"
    log_dir = progress.ROOT / "logs" / run
    try:
        assert "no run named" in progress.report(run)
        log_dir.mkdir(parents=True)
        (log_dir / "config.json").write_text(json.dumps({"timesteps": "1000000", "resume": "None"}))
        assert "no episode finished yet" in progress.report(run)

        (log_dir / "episodes.csv").write_text(
            "episode,timesteps,total_reward,rolling_mean,score,wave,won,crashes,purges,leaked,game_seed\n"
            "1,4000,10.0,10.0,100,5,0,0,20,3,11\n2,8000,30.0,20.0,300,9,1,0,40,1,12\n"
        )
        np.savez(log_dir / "evaluations.npz", timesteps=[5000, 10000], results=[[1.0, 3.0], [5.0, 7.0]], ep_lengths=[[1, 1], [1, 1]])
        text = progress.report(run)
        assert "8,000 / 1,000,000" in text
        assert "2 played" in text and "wins 50%" in text
        assert "best 6.0 at 10,000 steps" in text
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)

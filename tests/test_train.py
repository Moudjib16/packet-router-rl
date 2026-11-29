"""train.py runs end to end on a tiny budget, writes its logs and models, and exports them."""

import shutil

import numpy as np
import pandas as pd

import train

TINY = ["--n-envs", "1", "--n-steps", "512", "--batch-size", "256", "--eval-freq", "512", "--eval-games", "1"]


def cleanup(run):
    shutil.rmtree(train.ROOT / "models" / run, ignore_errors=True)
    shutil.rmtree(train.ROOT / "models" / "checkpoints" / run, ignore_errors=True)
    shutil.rmtree(train.ROOT / "logs" / run, ignore_errors=True)
    shutil.rmtree(train.ROOT / "results" / "training" / run, ignore_errors=True)
    for d in (train.ROOT / "logs" / "tensorboard").glob(f"{run}_*"):
        shutil.rmtree(d, ignore_errors=True)


def test_tiny_training_run_writes_logs_models_and_export():
    run = "pytest_tiny"
    try:
        train.main(["--timesteps", "1024", "--run", run, *TINY])
        assert (train.ROOT / "models" / run / "final_model.zip").exists()
        assert (train.ROOT / "models" / run / "best_model.zip").exists()
        assert (train.ROOT / "logs" / run / "config.json").exists()
        assert (train.ROOT / "logs" / run / "episodes.csv").exists()

        exported = train.ROOT / "results" / "training" / run
        for name in ("episodes.csv", "evaluations.npz", "config.json"):
            assert (exported / name).exists(), name
        assert list((exported / "episodes").glob("events.out.tfevents.*"))
        assert list((exported / "tensorboard").glob(f"{run}_*/events.out.tfevents.*"))
    finally:
        cleanup(run)


def test_export_ignores_runs_that_only_share_a_prefix(tmp_path):
    (tmp_path / "logs" / "a").mkdir(parents=True)
    (tmp_path / "logs" / "a" / "episodes.csv").write_text("episode\n")
    for name in ("a_1", "a_2", "a_b_1"):
        (tmp_path / "logs" / "tensorboard" / name).mkdir(parents=True)
    dst = train.export_run("a", root=tmp_path)
    assert sorted(p.name for p in (dst / "tensorboard").iterdir()) == ["a_1", "a_2"]
    assert (dst / "episodes.csv").exists()


def test_resume_extends_the_logs_instead_of_restarting_them():
    run = "pytest_resume"
    try:
        train.main(["--timesteps", "1024", "--run", run, *TINY])
        first = pd.read_csv(train.ROOT / "logs" / run / "episodes.csv")
        first_evals = np.load(train.ROOT / "logs" / run / "evaluations.npz")["timesteps"]

        train.main(["--timesteps", "1024", "--run", run, *TINY,
                    "--resume", str(train.ROOT / "models" / run / "final_model.zip")])
        both = pd.read_csv(train.ROOT / "logs" / run / "episodes.csv")
        evals = np.load(train.ROOT / "logs" / run / "evaluations.npz")["timesteps"]

        assert len(both) >= len(first)
        assert both["episode"].tolist() == list(range(1, len(both) + 1))
        assert both["timesteps"].is_monotonic_increasing
        assert len(evals) > len(first_evals)
        assert evals[: len(first_evals)].tolist() == first_evals.tolist()
    finally:
        cleanup(run)

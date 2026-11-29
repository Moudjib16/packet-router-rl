"""train.py runs end to end on a tiny budget and writes its logs and models."""

import shutil

import train


def test_tiny_training_run_writes_logs_and_models():
    run = "pytest_tiny"
    try:
        train.main(["--timesteps", "1024", "--run", run, "--n-envs", "1", "--n-steps", "512", "--batch-size", "256",
                    "--eval-freq", "1024", "--eval-games", "1"])
        assert (train.ROOT / "models" / run / "final_model.zip").exists()
        assert (train.ROOT / "models" / run / "best_model.zip").exists()
        assert (train.ROOT / "logs" / run / "config.json").exists()
        assert (train.ROOT / "logs" / run / "episodes.csv").exists()
    finally:
        shutil.rmtree(train.ROOT / "models" / run, ignore_errors=True)
        shutil.rmtree(train.ROOT / "models" / "checkpoints" / run, ignore_errors=True)
        shutil.rmtree(train.ROOT / "logs" / run, ignore_errors=True)
        for d in (train.ROOT / "logs" / "tensorboard").glob(f"{run}_*"):
            shutil.rmtree(d, ignore_errors=True)

"""One entry point for local or Ray PPO training with optional checkpoints."""

from pathlib import Path


def train(config, *, backend="local", ray_address=None, checkpoint_dir=None):
    """Train the grasp policy and return a TrainingRun.

    backend: "local" (threads in this process) or "ray" (an existing cluster at
    ray_address, e.g. "ray://127.0.0.1:10001" or "auto").
    checkpoint_dir: where step checkpoints go when config.checkpoint_every_steps > 0.
    """
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        if not config.checkpoint_every_steps:
            print("checkpoint_dir is set but config.checkpoint_every_steps is 0, so no checkpoints are saved")
    if backend == "local":
        from .checkpoints import DirectoryCheckpointSink
        from .local_backend import LocalRolloutBackend
        from .trainer import PPOTrainer

        sink = DirectoryCheckpointSink(checkpoint_dir, config) if checkpoint_dir is not None else None
        return PPOTrainer(config, checkpoint_sink=sink).fit(LocalRolloutBackend(config))
    if backend == "ray":
        from .ray_backend import train_on_ray

        return train_on_ray(config, ray_address, checkpoint_dir=checkpoint_dir)
    raise ValueError("backend must be 'local' or 'ray'")

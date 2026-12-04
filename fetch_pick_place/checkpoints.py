"""Save in-training PPO snapshots and load them back as TrainingRun objects.

Checkpoint payloads hold only NumPy arrays and plain Python values, so they can
travel from a Ray learner to the notebook without Torch on the relay actor.
Files are pickles named by environment step, e.g. step_000040320.ckpt.
"""

import pickle
import re
from pathlib import Path

import numpy as np

CHECKPOINT_SUFFIX = ".ckpt"
FINAL_CHECKPOINT = "final" + CHECKPOINT_SUFFIX
_STEP_PATTERN = re.compile(r"step_(\d+)\.ckpt$")


def checkpoint_payload(agent, normalizer, *, update, steps, logs):
    return {
        "update": int(update),
        "steps": int(steps),
        "dimensions": (int(agent.obs_dim), int(agent.action_dim)),
        "weights": {key: value.detach().cpu().numpy().copy() for key, value in agent.state_dict().items()},
        "normalizer": (normalizer.mean.copy(), normalizer.var.copy(), float(normalizer.count)),
        "logs": [dict(row) for row in logs],
    }


def save_checkpoint(path, config, payload):
    """Write atomically, so an interrupted save never leaves a truncated checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with open(partial, "wb") as handle:
        pickle.dump({"config": config, **payload}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(path)
    return path


class DirectoryCheckpointSink:
    """Trainer callback that writes each payload to <directory>/step_<steps>.ckpt."""

    def __init__(self, directory, config):
        self.directory = Path(directory)
        self.config = config

    def __call__(self, payload):
        path = self.directory / f"step_{payload['steps']:09d}{CHECKPOINT_SUFFIX}"
        save_checkpoint(path, self.config, payload)
        print(f"Saved checkpoint {path}", flush=True)


def list_checkpoints(directory):
    """Return [(steps, path)] for the step checkpoints in a directory, oldest first."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    found = []
    for path in directory.iterdir():
        match = _STEP_PATTERN.search(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def load_checkpoint(path):
    """Rebuild the TrainingRun saved at a checkpoint (agent, normalizer, config, logs so far)."""
    import torch

    from .policy import RunningMeanStd
    from .trainer import PPOTrainer, TrainingRun

    with open(path, "rb") as handle:
        saved = pickle.load(handle)
    config = saved["config"]
    agent = PPOTrainer(config).build_agent(*saved["dimensions"])
    agent.load_state_dict({key: torch.from_numpy(np.asarray(value)) for key, value in saved["weights"].items()})
    normalizer = RunningMeanStd(saved["dimensions"][0])
    normalizer.mean, normalizer.var, normalizer.count = saved["normalizer"]
    return TrainingRun(config, agent.eval(), normalizer, saved["logs"])


def checkpoint_steps(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)["steps"]

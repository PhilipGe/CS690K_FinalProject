"""Building blocks shared by the state encoders."""

import numpy as np

PROPRIOCEPTION_SIZE = 10


def proprioception(observation):
    """Gripper XYZ, gripper XYZ velocity, finger positions, finger velocities (10 values)."""
    fetch = observation["observation"]
    return np.concatenate([fetch[:3], fetch[20:23], fetch[9:11], fetch[23:25]])


def signed_log(values):
    """Compress heavy-tailed magnitudes (forces span ~0 to ~1000 N) while keeping sign."""
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.log1p(np.abs(values))

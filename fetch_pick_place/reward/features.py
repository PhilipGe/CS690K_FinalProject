"""Quantities shared by several rewards, read from the raw observation dict."""

import numpy as np

GRAVITY = 9.81


def inward_alignment(obs):
    """How directly each pad's contact normal points into the gripper, right then left.

    Normals point from the pad to the touched surface. Inner faces point along
    local -Y on the right finger and +Y on the left finger. Returns values in [0, 1].
    """
    normal = np.asarray(obs["finger_contact_normal"])
    return np.clip(np.array([-normal[0, 1], normal[1, 1]]), 0.0, 1.0)


def inward_load(obs):
    """Normal force along each pad's inward direction (N), right then left."""
    return np.asarray(obs["finger_normal_force"]) * inward_alignment(obs)


def pad_grip_credit(obs, full_load_n, half_credit_slip_mps):
    """Per-pad grip credit in [0, 1]: inward load up to full_load_n, discounted by slip."""
    load_credit = np.clip(inward_load(obs) / full_load_n, 0.0, 1.0)
    return load_credit / (1.0 + np.asarray(obs["finger_slip_speed"]) / half_credit_slip_mps)


def object_offset_in_gripper(obs):
    """Object centre minus grip site, in the grip site's frame (m).

    Grip-frame axes: x toward the fingertips, y along the closing direction,
    z across the finger width.
    """
    relative_world = np.asarray(obs["observation"])[6:9]
    return np.asarray(obs["gripper_rotation"]).T @ relative_world


def required_grip_force(obs, friction, safety_factor):
    """Total pad force (N) needed to hold the object by friction, times a safety factor."""
    weight = float(np.asarray(obs["object_mass"]).ravel()[0]) * GRAVITY
    return safety_factor * weight / friction


def check_positive(**values):
    for name, value in values.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")


def check_nonnegative(**values):
    for name, value in values.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be nonnegative and finite")

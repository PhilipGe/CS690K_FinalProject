# ── Shared grasp metric math ──────────────────────────────────────
# For finger forces f_L and f_R and target force f_t:
#
#   force_quality = sqrt(min(f_L/f_t, 1) · min(f_R/f_t, 1))
#   balance       = min(f_L, f_R) / (max(f_L, f_R) + 1e-6)
#
# For maximum force f_max:
#   overload = max(0, max(f_L, f_R) - f_max) / f_max
#
# If force or other grasp data is unavailable, reward implementations
# fall back to the negative Euclidean distance to the goal.
# ─────────────────────────────────────────────────────────────────

import numpy as np

from .base import goal_distance


def force_signals(info, *, grasp_phase=False):
    prefix = "grasp_" if grasp_phase else ""
    left_key = f"{prefix}left_finger_force"
    right_key = f"{prefix}right_finger_force"
    if left_key not in info or right_key not in info:
        return None
    return (
        max(0.0, float(info[left_key])),
        max(0.0, float(info[right_key])),
    )


def contact_quality(left, right, target_force):
    left_quality = min(left / target_force, 1.0)
    right_quality = min(right / target_force, 1.0)
    bilateral = np.sqrt(left_quality * right_quality)
    balance = min(left, right) / (max(left, right) + 1e-6)
    return bilateral, balance


def overload(left, right, max_force):
    return max(0.0, max(left, right) - max_force) / max_force


def distance_fallback(achieved_goal, desired_goal):
    return -goal_distance(achieved_goal, desired_goal)

"""Dense reward from textbook two-finger grasp geometry, using privileged object pose."""

from dataclasses import dataclass

import numpy as np

from .base import Reward
from .features import check_nonnegative, check_positive, inward_alignment, object_offset_in_gripper


@dataclass(frozen=True)
class GraspGeometryReward(Reward):
    """Reward a centred, opposed two-pad grasp at every step and grasp success at LIFT.

    Geometry score g in [0, 1]:
      0.5 * centring: 1 when the object centre is at the grip site, 0 at centring_scale_m away.
      0.5 * opposition: both pads loaded with contact normals pointing straight inward,
            so the two contact forces oppose each other (a force-closure grip).
    ADJUST: shaping_weight * (g - 1) - step_cost, in [-shaping_weight - step_cost, 0].
    LIFT: +1 on grasp success, -1 otherwise.
    """

    centring_scale_m: float = 0.02
    min_contact_n: float = 0.5
    shaping_weight: float = 0.05
    step_cost: float = 0.002

    def __post_init__(self):
        check_positive(centring_scale_m=self.centring_scale_m, min_contact_n=self.min_contact_n)
        check_nonnegative(shaping_weight=self.shaping_weight, step_cost=self.step_cost)

    def geometry_score(self, obs):
        offset = np.linalg.norm(object_offset_in_gripper(obs))
        centring = np.clip(1.0 - offset / self.centring_scale_m, 0.0, 1.0)
        loaded = np.asarray(obs["finger_normal_force"]) > self.min_contact_n
        opposition = float(np.min(loaded * inward_alignment(obs)))
        return 0.5 * centring + 0.5 * opposition

    def compute_reward(self, obs, info):
        if info["lift_requested"]:
            return 1.0 if info["grasp_success"] else -1.0
        return float(self.shaping_weight * (self.geometry_score(obs) - 1.0) - self.step_cost)

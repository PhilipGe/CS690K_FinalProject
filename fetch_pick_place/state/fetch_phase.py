"""Fetch features augmented with a stateless estimate of the scripted phase."""

from dataclasses import dataclass
from typing import ClassVar, Tuple

import numpy as np

from .fetch_goal import FetchGoalStateEncoder


@dataclass(frozen=True)
class FetchPhaseStateEncoder(FetchGoalStateEncoder):
    """Append one hot bit for the phase estimated from the current geometry.

    The estimates do not track the scripted controller's grasp timer or saved
    lift target. Transport and hold share a category because the controller
    uses the same action rule for both.
    """

    PHASES: ClassVar[Tuple[str, ...]] = (
        "APPROACH", "DESCEND", "GRASP", "LIFT", "TRANSPORT_OR_HOLD",
    )

    tabletop_cube_z: float = 0.425
    hover_height: float = 0.08
    lift_height: float = 0.05
    position_tolerance: float = 0.01
    max_grasp_finger_position: float = 0.035

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (super().expected_shape[0] + len(self.PHASES),)

    def infer_phase(self, observation) -> str:
        features = observation["observation"]
        cube = observation["achieved_goal"]
        goal = observation["desired_goal"]
        cube_from_gripper = features[6:9]
        fingers = features[9:11]
        tolerance = self.position_tolerance
        max_finger = np.max(fingers)

        # Nearby, partly closed fingers suggest a grasp. This is a geometry
        # test, so a missed grasp can look similar without contact sensors.
        if (np.linalg.norm(cube_from_gripper) <= 2 * tolerance
                and max_finger <= self.max_grasp_finger_position):
            clearance = cube[2] - self.tabletop_cube_z
            if np.linalg.norm(goal - cube) <= tolerance or clearance >= self.lift_height - tolerance:
                return "TRANSPORT_OR_HOLD"
            if clearance > tolerance:
                return "LIFT"
            return "GRASP"

        gripper_above_cube = -cube_from_gripper[2]
        aligned = np.linalg.norm(cube_from_gripper[:2]) <= tolerance
        in_hover_range = -tolerance <= gripper_above_cube <= self.hover_height + tolerance
        if not aligned or not in_hover_range:
            return "APPROACH"
        if gripper_above_cube > tolerance:
            return "DESCEND"
        return "GRASP"

    def encode(self, observation) -> np.ndarray:
        state = super().encode(observation)
        one_hot = np.zeros(len(self.PHASES), dtype=np.float32)
        one_hot[self.PHASES.index(self.infer_phase(observation))] = 1.0
        return np.concatenate((state, one_hot))

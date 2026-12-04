"""Hand-designed touch features a grasp expert would check."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from .features import PROPRIOCEPTION_SIZE, proprioception, signed_log

ENGINEERED_TOUCH_SIZE = 11


@dataclass(frozen=True)
class EngineeredTouchEncoder(StateEncoder):
    """Proprioception plus 11 touch summaries (21 values).

    Touch features, in order:
      0     log(1 + total pad force)
      1     force imbalance (right - left) / (right + left), 0 without contact
      2-3   log(1 + inward load) per pad (normal force along the pad's inward axis)
      4     log(1 + worst slip / slip_scale_mps)
      5-6   fraction of each pad's load on its tip half, 0 without contact
      7-8   contact offset across the finger width per pad, in units of half_width_m
      9-10  signed log of each finger's actuator effort
    """

    slip_scale_mps: float = 0.02
    half_width_m: float = 0.0135

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (PROPRIOCEPTION_SIZE + ENGINEERED_TOUCH_SIZE,)

    def encode(self, observation) -> np.ndarray:
        force = np.asarray(observation["finger_normal_force"], dtype=np.float64)
        total = force.sum()
        loaded = force > 0
        normal = observation["finger_contact_normal"]
        inward = force * np.clip([-normal[0, 1], normal[1, 1]], 0.0, 1.0)
        zone = observation["finger_zone_load"]
        tip_fraction = np.divide(zone[:, 0], force, out=np.zeros(2), where=loaded)
        lateral = observation["finger_contact_position"][:, 2] / self.half_width_m
        touch = np.concatenate([
            [np.log1p(total)],
            [(force[0] - force[1]) / total if total > 0 else 0.0],
            np.log1p(inward),
            [np.log1p(np.max(observation["finger_slip_speed"]) / self.slip_scale_mps)],
            tip_fraction,
            lateral,
            signed_log(observation["finger_actuator_effort"]),
        ])
        return np.concatenate([proprioception(observation), touch]).astype(np.float32)

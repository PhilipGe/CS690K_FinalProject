"""Instantaneous feedback from the two Fetch finger pads, ordered right then left."""

import mujoco
import numpy as np


# Field order also defines the tactile portion of the PPO state.
FINGER_FEEDBACK_SHAPES = {
    "finger_normal_force": (2,),
    "finger_tangential_force": (2,),
    "finger_slip_speed": (2,),
    "finger_contact_position": (2, 3),
    "finger_contact_normal": (2, 3),
    "finger_zone_load": (2, 2),  # tip, proximal for each pad
    "finger_actuator_effort": (2,),
}


def finger_feedback(model, data, pad_indices, actuator_ids):
    """Aggregate loaded contacts with any surface in each pad geom's local frame."""
    feedback = {key: np.zeros(shape) for key, shape in FINGER_FEEDBACK_SHAPES.items()}
    feedback["finger_actuator_effort"][:] = data.actuator_force[actuator_ids]
    loads = feedback["finger_normal_force"]
    wrench = np.empty(6)
    jac_first = np.empty((3, model.nv))
    jac_second = np.empty_like(jac_first)

    for index, contact in enumerate(data.contact):
        first, second = contact.geom
        if first not in pad_indices and second not in pad_indices:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        load = wrench[0]
        if load <= 0:
            continue

        # Evaluate both surface velocities at the same world point (m/s).
        mujoco.mj_jac(model, data, jac_first, None, contact.pos, model.geom_bodyid[first])
        mujoco.mj_jac(model, data, jac_second, None, contact.pos, model.geom_bodyid[second])
        relative_velocity = (jac_second - jac_first) @ data.qvel
        axes = contact.frame.reshape(3, 3)  # normal, tangent 1, tangent 2 (rows)
        slip_speed = np.linalg.norm(axes[1:] @ relative_velocity)
        shear_force = np.linalg.norm(wrench[1:3])

        for geom, sign in ((first, 1), (second, -1)):
            if geom not in pad_indices:
                continue
            finger = pad_indices[geom]
            world_to_pad = data.geom_xmat[geom].reshape(3, 3).T
            point = world_to_pad @ (contact.pos - data.geom_xpos[geom])
            normal = world_to_pad @ (sign * axes[0])  # pad toward other surface
            loads[finger] += load
            feedback["finger_tangential_force"][finger] += shear_force
            feedback["finger_slip_speed"][finger] += load * slip_speed
            feedback["finger_contact_position"][finger] += load * point
            feedback["finger_contact_normal"][finger] += load * normal
            zone = 0 if point[0] >= 0 else 1  # local +X points toward the tip
            feedback["finger_zone_load"][finger, zone] += load

    for finger, load in enumerate(loads):
        if load > 0:
            for key in ("finger_slip_speed", "finger_contact_position", "finger_contact_normal"):
                feedback[key][finger] /= load
    return feedback

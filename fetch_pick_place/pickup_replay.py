"""Render selected pickup windows at MuJoCo physics-step resolution."""

from copy import copy
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .env import OBJECT_BODY_NAMES, OBJECT_JOINT_NAMES, OBJECT_NAMES


def _pickup_windows(episode, times, before, after):
    recording = episode.recording
    duration = (len(recording.states) - 1) * recording.dt
    if len(times) != len(episode.object_order):
        raise ValueError("Provide one pickup time per object in pick order.")
    padding_before = np.broadcast_to(np.asarray(before, dtype=float), (len(times),))
    padding_after = np.broadcast_to(np.asarray(after, dtype=float), (len(times),))
    if not np.isfinite([padding_before, padding_after]).all() or (
        np.any(padding_before < 0) or np.any(padding_after < 0)
    ):
        raise ValueError("Before and after must be finite, nonnegative times in seconds.")

    attempts = {}
    phases = recording.phase_names
    start_step = 0
    for (obj, phase), group in groupby(zip(episode.object_indices, phases)):
        stop_step = start_step + sum(1 for _ in group)
        if phase == "GRASP":
            end_step = stop_step
            # Phase labels are sampled before the command. The last GRASP
            # decision already executes the first lift motion on a handoff.
            if stop_step < len(phases) and phases[stop_step] == "LIFT":
                end_step -= 1
            attempts.setdefault(obj, []).append((start_step * recording.dt, end_step * recording.dt))
        start_step = stop_step

    windows = []
    for obj, time, lead, tail in zip(episode.object_order, times, padding_before, padding_after):
        candidates = attempts.get(obj)
        if not candidates:
            print(f"{OBJECT_NAMES[obj]}: no recorded GRASP phase.")
            continue
        if time is None:
            grasp_start, grasp_end = candidates[0]
        else:
            time = float(time)
            if not np.isfinite(time) or not 0 <= time <= duration:
                raise ValueError(f"{OBJECT_NAMES[obj]} pickup time must be between 0 and {duration:.2f} s.")
            grasp_start, grasp_end = min(
                candidates, key=lambda span: max(span[0] - time, time - span[1], 0)
            )
        windows.append((OBJECT_NAMES[obj], grasp_start, grasp_end,
                        max(0, grasp_start - lead), min(duration, grasp_end + tail)))
    return windows


def _physics_frames(episode, model, ticks):
    """Reconstruct requested physics ticks from the surrounding control-step snapshots."""
    recording = episode.recording
    stride = round(recording.dt / model.opt.timestep)
    sim = mujoco.MjData(model)
    view = mujoco.MjData(model)
    geoms = [model.geom(f"{name}_geom").id for name in OBJECT_BODY_NAMES]
    joints = [model.joint(name).id for name in OBJECT_JOINT_NAMES]
    object_qpos = model.jnt_qposadr[joints][:, None] + np.arange(7)
    object_qvel = model.jnt_dofadr[joints][:, None] + np.arange(6)
    last = len(recording.states) - 1
    for step, group in groupby(ticks, key=lambda tick: min(tick // stride, last - 1)):
        active = np.arange(len(geoms)) == episode.object_indices[step]
        model.geom_contype[geoms] = active
        model.geom_conaffinity[geoms] = active
        mujoco.mj_setState(model, sim, recording.states[step], recording.fields)
        # Fetch holds the six-object layout fixed except for the active object.
        frozen = object_qpos[~active]
        fixed_positions = sim.qpos[frozen].copy()
        sim.qvel[object_qvel[~active]] = 0
        # ctrl and the mocap target stay constant over the command. The right
        # endpoint stores the settings that produced this interval.
        mujoco.mj_setState(model, view, recording.states[step + 1], recording.fields)
        sim.ctrl[:] = view.ctrl
        sim.mocap_pos[:] = view.mocap_pos
        sim.mocap_quat[:] = view.mocap_quat
        previous = step * stride
        for tick in group:
            if tick == step * stride or tick == last * stride:
                recording.restore_frame(view, tick // stride)
            else:
                mujoco.mj_step(model, sim, nstep=int(tick - previous))
                view.qpos[:] = sim.qpos
                view.qpos[frozen] = fixed_positions
                view.mocap_pos[:] = sim.mocap_pos
                view.mocap_quat[:] = sim.mocap_quat
                mujoco.mj_forward(model, view)
            yield view
            previous = tick


def _object_windows(episode, start_phase, before, after, objects=None):
    """One window per object in pick order, from its first `start_phase` step to its last step."""
    recording = episode.recording
    duration = (len(recording.states) - 1) * recording.dt
    indices = np.asarray(episode.object_indices)
    phases = np.asarray(recording.phase_names)
    windows = []
    for obj in episode.object_order:
        if objects is not None and OBJECT_NAMES[obj] not in objects:
            continue
        steps = np.flatnonzero(indices == obj)
        if steps.size == 0:
            print(f"{OBJECT_NAMES[obj]}: never became the active object.")
            continue
        starts = steps[phases[steps] == start_phase]
        first = starts[0] if starts.size else steps[0]
        # A step's motion ends at the next recorded state.
        cycle_start, cycle_end = first * recording.dt, (steps[-1] + 1) * recording.dt
        label = f"{OBJECT_NAMES[obj]} · {start_phase} to end of cycle {cycle_start:.2f}–{cycle_end:.2f} s"
        windows.append((label, max(0, cycle_start - before), min(duration, cycle_end + after)))
    return windows


def _render_clips(episode, windows, *, speed, fps, camera):
    """Render (label, start, end) windows at physics-step resolution and show them inline."""
    import imageio_ffmpeg
    from IPython.display import Video, display

    model = copy(episode.recording.model)
    dt = model.opt.timestep
    if not np.isfinite([fps, speed]).all() or min(fps, speed) <= 0 or fps / speed > 1 / dt:
        raise ValueError(f"Choose positive fps and speed with fps / speed ≤ {1 / dt:g} physics frames/s.")
    width, height = 1280, 960
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    options = mujoco.MjvOption()
    if camera == "gripper_follow":
        options.geomgroup[2] = 0

    with TemporaryDirectory() as directory, mujoco.Renderer(model, height, width) as renderer:
        for index, (label, start, end) in enumerate(windows):
            count = int(np.floor((end - start) * fps / speed + 1e-9)) + 1
            ticks = np.rint((start + np.arange(count) * speed / fps) / dt).astype(int)
            end_tick = round(end / dt)
            if ticks[-1] < end_tick:
                ticks = np.append(ticks, end_tick)
            path = Path(directory) / f"clip-{index}.mp4"
            writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps,
                                                 codec="libx264", quality=8)
            writer.send(None)
            try:
                for data in _physics_frames(episode, model, ticks):
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    writer.send(renderer.render())
            finally:
                writer.close()
            print(f"{label} · clip {start:.2f}–{end:.2f} s · {speed:g}× speed")
            display(Video(data=path.read_bytes(), embed=True, mimetype="video/mp4", width=900))


def show_pickup_clips(episode, times, *, before=0.4, after=0.4, speed=0.25, fps=60,
                      camera="gripper_follow"):
    """Show each selected GRASP attempt with scalar or per-object padding in seconds."""
    windows = [
        (f"{name} · GRASP {grasp_start:.2f}–{grasp_end:.2f} s", start, end)
        for name, grasp_start, grasp_end, start, end in _pickup_windows(episode, times, before, after)
    ]
    if windows:
        _render_clips(episode, windows, speed=speed, fps=fps, camera=camera)


def show_object_clips(episode, *, start_phase="DESCEND", before=0.0, after=0.0, speed=0.25, fps=60,
                      camera="gripper_follow", objects=None):
    """Show each object's pick-up and put-down at physics-step resolution, in pick order.

    A clip runs from the object's first `start_phase` step (DESCEND by default) through
    its last step as the active object, when it is placed or the episode ends, padded
    by `before` and `after` seconds. `objects` limits the clips to those object names.
    """
    if objects is not None:
        unknown = set(objects) - set(OBJECT_NAMES)
        if unknown:
            raise ValueError(f"Unknown objects {sorted(unknown)}; choose from {list(OBJECT_NAMES)}")
    windows = _object_windows(episode, start_phase, before, after, objects)
    if windows:
        _render_clips(episode, windows, speed=speed, fps=fps, camera=camera)

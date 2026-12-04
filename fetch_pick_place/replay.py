"""Recordings shared by the inline and native MuJoCo viewers."""

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Sequence

import mujoco
import numpy as np

from .env import ASSET

REPLAY_FIELDS = mujoco.mjtState.mjSTATE_INTEGRATION


def capture_state(sim):
    state = np.empty(mujoco.mj_stateSize(sim.model, REPLAY_FIELDS))
    mujoco.mj_getState(sim.model, sim.data, state, REPLAY_FIELDS)
    return state


@dataclass
class EpisodeRecording:
    model: mujoco.MjModel
    states: np.ndarray
    dt: float
    title: str
    phase_names: Optional[Sequence[str]] = None
    fields: int = int(REPLAY_FIELDS)

    def restore_frame(self, data, index):
        mujoco.mj_setState(self.model, data, self.states[index], self.fields)
        mujoco.mj_forward(self.model, data)

    def save(self, path):
        np.savez(
            path,
            states=self.states,
            dt=self.dt,
            fields=self.fields,
            site_pos=self.model.site_pos,
            eq_data=self.model.eq_data,
        )

    @classmethod
    def load(cls, path):
        model = mujoco.MjModel.from_xml_path(str(ASSET))
        with np.load(path, allow_pickle=False) as replay:
            states = replay["states"]
            dt = replay["dt"].item()
            fields = replay["fields"].item()
            model.site_pos[:] = replay["site_pos"]
            model.eq_data[:] = replay["eq_data"]

        state_size = mujoco.mj_stateSize(model, fields)
        if states.ndim != 2 or len(states) < 2 or states.shape[1] != state_size:
            raise ValueError("Replay states do not match the Fetch model or contain no actions")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Replay timestep must be finite and greater than zero")
        return cls(model, states, dt, title="Recorded PPO episode", fields=fields)


def show_inline(recording, show_animation=True, *, camera="external_camera_0"):
    import matplotlib.pyplot as plt

    num_frames = len(recording.states)
    indices = np.linspace(0, num_frames - 1, min(6, num_frames)).astype(int)
    frame_indices = range(num_frames) if show_animation else indices
    data = mujoco.MjData(recording.model)
    frames = []
    options = mujoco.MjvOption()
    if camera == "gripper_follow":
        options.geomgroup[2] = 0  # Hide the translucent mocap guide in the close-up.
    with mujoco.Renderer(recording.model, height=480, width=640) as renderer:
        for index in frame_indices:
            recording.restore_frame(data, index)
            renderer.update_scene(data, camera=camera, scene_option=options)
            frames.append(renderer.render())

    key_frames = [frames[index] for index in indices] if show_animation else frames
    fig, axes = plt.subplots(1, len(indices), figsize=(15, 3), squeeze=False)
    fig.suptitle(recording.title)
    for ax, index, frame in zip(axes[0], indices, key_frames):
        ax.imshow(frame)
        caption = f"Step {index}"
        if recording.phase_names is not None:
            phase = recording.phase_names[index - 1] if index else "START"
            caption += f" · {phase}"
        ax.set_title(f"{index * recording.dt:.2f} s · {caption}")
        ax.axis("off")
    fig.tight_layout()
    plt.show()

    if show_animation:
        from IPython.display import HTML, display
        from matplotlib.animation import FuncAnimation

        fig, ax = plt.subplots(figsize=(6, 4.5))
        title = ax.set_title(recording.title)
        ax.axis("off")
        image = ax.imshow(frames[0])

        def update(index):
            image.set_data(frames[index])
            title.set_text(f"{recording.title} · {index * recording.dt:.2f} s")
            return image, title

        animation = FuncAnimation(
            fig, update, frames=len(frames), interval=recording.dt * 1000, blit=True
        )
        plt.close(fig)
        # Keep every recorded step available on the notebook's scrubber.
        with plt.rc_context({"animation.frame_format": "jpeg", "animation.embed_limit": float("inf")}):
            display(HTML(animation.to_jshtml()))


def open_in_mjpython(recording, speed=1.0):
    if sys.platform != "darwin":
        raise RuntimeError("Open the mjpython viewer from a local macOS notebook kernel.")
    mjpython = shutil.which(str(Path(sys.executable).with_name("mjpython")))
    mjpython = mjpython or shutil.which("mjpython")
    if mjpython is None:
        raise RuntimeError("mjpython was not found in the notebook kernel's environment or PATH.")

    viewer_script = ASSET.parents[2] / "view_pick_and_place.py"
    with TemporaryDirectory(prefix="fetch-ppo-replay-") as directory:
        replay_path = Path(directory) / "episode.npz"
        recording.save(replay_path)
        print(f"Opening {recording.title}. Close the window to continue.", flush=True)
        subprocess.run(
            [mjpython, str(viewer_script), "--replay", str(replay_path), "--speed", str(speed)],
            check=True,
        )

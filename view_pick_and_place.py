"""Play a scripted or recorded Fetch episode in the interactive MuJoCo viewer."""

import argparse
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np

from fetch_pick_place.env import DEFAULT_SEED, make_env
from fetch_pick_place.replay import EpisodeRecording
from fetch_pick_place.scripted import PickAndPlaceController


def _play_episode(model, data, step_interval, reset_episode, advance_episode):
    from mujoco import viewer as mujoco_viewer

    keys = SimpleQueue()

    def on_key(key):
        if key in (ord("P"), ord("R")):
            keys.put(key)

    paused = False
    finished = False
    reset_episode()

    with mujoco_viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [1.3, 0.75, 0.5]
            viewer.cam.distance = 2.3
            viewer.cam.azimuth = 132.0
            viewer.cam.elevation = -22.0
        viewer.sync()

        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                while not keys.empty():
                    if keys.get() == ord("R"):
                        reset_episode()
                        finished = False
                        paused = False
                    else:
                        paused = not paused

                if not paused and not finished:
                    finished = advance_episode()

            viewer.sync()
            interval = 1 / 30 if paused or finished else step_interval
            time.sleep(max(0.0, interval - (time.perf_counter() - start)))


def run_viewer(seed=DEFAULT_SEED, speed=1.0):
    """Play the scripted rollout in a MuJoCo window."""
    env = make_env()
    sim = env.unwrapped
    controller = PickAndPlaceController()
    obs = None

    def reset_episode():
        nonlocal obs
        controller.reset()
        obs, _ = env.reset(seed=seed)

    def advance_episode():
        nonlocal obs
        obs, _, terminated, truncated, info = env.step(controller(obs))
        finished = terminated or truncated
        if finished:
            distance = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
            print(
                f"Success: {bool(info['is_success'])}. Final cube-to-target distance: "
                f"{distance:.4f} m. Press R to replay.",
                flush=True,
            )
        return finished

    print(f"Fetch pick and place, seed {seed}. P pauses or resumes. R replays.", flush=True)
    try:
        _play_episode(sim.model, sim.data, sim.dt / speed, reset_episode, advance_episode)
    finally:
        env.close()


def run_recorded_replay(path, speed=1.0):
    """Play the saved simulation states of a PPO episode."""
    recording = EpisodeRecording.load(path)
    data = mujoco.MjData(recording.model)
    frame = 0

    def reset_episode():
        nonlocal frame
        frame = 0
        recording.restore_frame(data, frame)

    def advance_episode():
        nonlocal frame
        frame += 1
        recording.restore_frame(data, frame)
        return frame == len(recording.states) - 1

    print("Recorded PPO episode. P pauses or resumes. R replays.", flush=True)
    _play_episode(recording.model, data, recording.dt / speed, reset_episode, advance_episode)


def main():
    parser = argparse.ArgumentParser(description="Watch a Fetch pick-and-place episode.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="cube and target seed")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    parser.add_argument("--replay", type=Path, help="recorded PPO episode saved by the notebook")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and greater than zero")

    try:
        if args.replay is None:
            run_viewer(seed=args.seed, speed=args.speed)
        else:
            run_recorded_replay(args.replay, speed=args.speed)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

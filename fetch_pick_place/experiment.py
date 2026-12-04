"""Sweep reward x state-encoder variants of the grasp MDP, then score and reload them.

Layout of a sweep directory:

    <sweep_dir>/sweep.json                         settings of the sweep
    <sweep_dir>/<reward>__<encoder>/seed_<k>/
        checkpoints/step_<steps>.ckpt              in-training snapshots
        final.ckpt                                 the finished run
        eval.json                                  deterministic evaluation scores
        error.txt                                  traceback, if the run failed

A run with an eval.json is complete and is skipped when the sweep is rerun.
"""

import json
import pickle
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .checkpoints import FINAL_CHECKPOINT, list_checkpoints, load_checkpoint, save_checkpoint
from .reward import GentleGraspReward, GraspGeometryReward, LiftStabilityReward, SparseReward, TactileLiftReward
from .state import (
    BlindStateEncoder, EngineeredTouchEncoder, GraspStateEncoder, TouchHistoryEncoder, VisionStateEncoder,
)

# Name -> factory. Order sets plot order and colours.
REWARDS: Dict[str, Callable] = {
    "sparse": SparseReward,
    "tactile_lift": TactileLiftReward,
    "grasp_geometry": GraspGeometryReward,
    "lift_stability": LiftStabilityReward,
    "gentle": GentleGraspReward,
}
ENCODERS: Dict[str, Callable] = {
    "blind": BlindStateEncoder,
    "raw_touch": GraspStateEncoder,
    "engineered_touch": EngineeredTouchEncoder,
    "vision": VisionStateEncoder,
    "touch_history": TouchHistoryEncoder,
}

EVAL_FILE = "eval.json"
ERROR_FILE = "error.txt"


@dataclass(frozen=True)
class Variant:
    reward_name: str
    encoder_name: str
    reward: object
    encoder: object

    @property
    def name(self):
        return f"{self.reward_name}__{self.encoder_name}"


def grid(rewards: Optional[Dict[str, Callable]] = None, encoders: Optional[Dict[str, Callable]] = None):
    """Every reward paired with every encoder, rewards in the outer loop."""
    rewards = REWARDS if rewards is None else rewards
    encoders = ENCODERS if encoders is None else encoders
    return [
        Variant(reward_name, encoder_name, make_reward(), make_encoder())
        for reward_name, make_reward in rewards.items()
        for encoder_name, make_encoder in encoders.items()
    ]


def run_dir(sweep_dir, reward_name, encoder_name, seed):
    return Path(sweep_dir) / f"{reward_name}__{encoder_name}" / f"seed_{seed}"


# --------------------------------------------------------------------------- evaluation

def evaluate_grasp_policy(run, episodes=50, first_seed=10_000):
    """Run the deterministic policy on fixed grasp-training seeds.

    Returns (summary, per-episode rows). Success is the environment's grasp check,
    so it is comparable across rewards; return is only comparable within a reward.
    """
    from .env import make_ppo_env
    from .evaluation import PPOEvaluator

    policy = PPOEvaluator(run).grasp_action
    env = make_ppo_env(run.config)
    rows = []
    try:
        for seed in range(first_seed, first_seed + episodes):
            obs, _ = env.reset(seed=seed)
            episode_return, finished = 0.0, False
            while not finished:
                obs, reward, terminated, truncated, info = env.step(policy(obs))
                episode_return += reward
                finished = terminated or truncated
            lifted = bool(info["lift_requested"])
            rows.append({
                "seed": seed,
                "object_index": int(info["object_index"]),
                "success": bool(info["grasp_success"]),
                "lifted": lifted,
                "adjust_steps": int(info["adjust_steps"]),
                "return": float(episode_return),
                "handoff_force_n": float(np.sum(info["handoff_normal_force"])) if lifted else float("nan"),
                "lift_drift_mm": 1000.0 * info["lift_drift_m"] if lifted else float("nan"),
                "lift_tilt_deg": float(np.degrees(info["lift_tilt_rad"])) if lifted else float("nan"),
            })
    finally:
        env.close()

    def column(key, where=None):
        values = [row[key] for row in rows if where is None or row[where]]
        return np.asarray(values, dtype=np.float64)

    def median(values):
        return float(np.median(values)) if len(values) else float("nan")

    summary = {
        "success_rate": float(column("success").mean()),
        "lift_rate": float(column("lifted").mean()),
        "mean_adjust_steps": float(column("adjust_steps").mean()),
        "mean_return": float(column("return").mean()),
        "median_handoff_force_n": median(column("handoff_force_n", "lifted")),
        "median_lift_drift_mm": median(column("lift_drift_mm", "success")),
        "median_lift_tilt_deg": median(column("lift_tilt_deg", "success")),
        "success_by_object": {
            str(index): float(np.mean([row["success"] for row in rows if row["object_index"] == index]))
            for index in sorted({row["object_index"] for row in rows})
        },
    }
    return summary, rows


def evaluate_full_task(run, episodes=5, first_seed=20_000):
    """Mean objects placed (of 6) when the learned grasp runs inside the scripted task."""
    from .env import MAX_EPISODE_STEPS
    from .evaluation import PPOEvaluator
    from .scripted import run_scripted_episode

    policy = PPOEvaluator(run).grasp_action
    placed = []
    for seed in range(first_seed, first_seed + episodes):
        episode = run_scripted_episode(seed, MAX_EPISODE_STEPS, grasp_policy=policy)
        placed.append(len({
            index for index, success in zip(episode.object_indices, episode.successes) if success
        }))
    return float(np.mean(placed))


# --------------------------------------------------------------------------- sweep

def run_sweep(
    sweep_dir,
    variants: Sequence[Variant],
    base_config,
    *,
    seeds=(0, 1, 2),
    backend="local",
    ray_address=None,
    eval_episodes=50,
    eval_first_seed=10_000,
    full_task_episodes=5,
    stop_on_error=False,
    on_event: Optional[Callable[[dict], None]] = None,
):
    """Train and evaluate every variant for every seed, skipping finished runs.

    Seeds form the outer loop, so a partial sweep already covers the whole grid
    once. Each run uses base_config with its reward, encoder and seed swapped in.
    A failed run writes error.txt and the sweep moves on unless stop_on_error.
    on_event, if given, receives a dict per run with "event" set to "started",
    "skipped", "finished" or "failed", plus "label", "index" (1-based) and "total".
    Returns load_results(sweep_dir).
    """
    notify = on_event if on_event is not None else (lambda event: None)
    sweep_dir = Path(sweep_dir)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    names = [variant.name for variant in variants]
    if len(set(names)) != len(names):
        raise ValueError("Variant names must be unique")
    _write_json(sweep_dir / "sweep.json", {
        "variants": [
            {"name": v.name, "reward": repr(v.reward), "encoder": repr(v.encoder)} for v in variants
        ],
        "seeds": list(seeds),
        "backend": backend,
        "base_config": repr(base_config),
        "eval_episodes": eval_episodes,
        "eval_first_seed": eval_first_seed,
        "full_task_episodes": full_task_episodes,
    })

    total = len(variants) * len(seeds)
    failures = []
    started = perf_counter()
    index = 0
    for seed in seeds:
        for variant in variants:
            index += 1
            directory = run_dir(sweep_dir, variant.reward_name, variant.encoder_name, seed)
            label = f"{variant.name} · seed {seed}"
            event = {"label": label, "index": index, "total": total, "run_dir": str(directory)}
            if (directory / EVAL_FILE).exists():
                print(f"[skip] {label} is already evaluated")
                notify({"event": "skipped", **event})
                continue
            print(f"\n=== [{index}/{total}] {label} ===", flush=True)
            notify({"event": "started", **event})
            try:
                _run_one(
                    directory, variant, seed, base_config, backend, ray_address,
                    eval_episodes, eval_first_seed, full_task_episodes,
                )
            except KeyboardInterrupt:
                raise
            except Exception:
                message = traceback.format_exc()
                directory.mkdir(parents=True, exist_ok=True)
                (directory / ERROR_FILE).write_text(message)
                failures.append(label)
                print(f"[error] {label} failed; traceback in {directory / ERROR_FILE}", flush=True)
                notify({"event": "failed", **event})
                if stop_on_error:
                    raise
            else:
                notify({"event": "finished", **event})
    done = sum(1 for _ in sweep_dir.glob(f"*/seed_*/{EVAL_FILE}"))
    print(f"\nSweep finished in {(perf_counter() - started) / 60:.1f} min: "
          f"{done} evaluated runs in {sweep_dir}, {len(failures)} failed this pass (of {total} planned).")
    for label in failures:
        print(f"  failed: {label}")
    return load_results(sweep_dir)


def _run_one(directory, variant, seed, base_config, backend, ray_address,
             eval_episodes, eval_first_seed, full_task_episodes):
    from .training import train

    config = replace(base_config, reward=variant.reward, state_encoder=variant.encoder, seed=seed)
    checkpoint_dir = directory / "checkpoints"
    # A rerun after a crash restarts training; drop the stale partial run first.
    for _, stale in list_checkpoints(checkpoint_dir):
        stale.unlink()
    for stale in (directory / ERROR_FILE, directory / FINAL_CHECKPOINT):
        if stale.exists():
            stale.unlink()

    train_started = perf_counter()
    run = train(config, backend=backend, ray_address=ray_address, checkpoint_dir=checkpoint_dir)
    train_seconds = perf_counter() - train_started
    _save_final(directory / FINAL_CHECKPOINT, run)

    summary, episodes = evaluate_grasp_policy(run, eval_episodes, eval_first_seed)
    if full_task_episodes:
        summary["full_task_objects_placed"] = evaluate_full_task(run, full_task_episodes)
    summary.update({
        "reward": variant.reward_name,
        "encoder": variant.encoder_name,
        "seed": seed,
        "state_size": int(variant.encoder.expected_shape[0]),
        "train_steps": int(run.logs[-1]["steps"]) if run.logs else 0,
        "train_seconds": train_seconds,
        "final_train_success": float(run.logs[-1]["final_success"]) if run.logs else float("nan"),
        "episodes": episodes,
    })
    _write_json(directory / EVAL_FILE, summary)
    print(f"Eval success {summary['success_rate']:.1%} | lift rate {summary['lift_rate']:.1%} | "
          f"mean ADJUST steps {summary['mean_adjust_steps']:.1f}", flush=True)


def _save_final(path, run):
    from .checkpoints import checkpoint_payload

    steps = int(run.logs[-1]["steps"]) if run.logs else 0
    payload = checkpoint_payload(run.agent, run.normalizer, update=len(run.logs), steps=steps, logs=run.logs)
    save_checkpoint(path, run.config, payload)


def _write_json(path, data):
    def default(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    partial = Path(str(path) + ".partial")
    partial.write_text(json.dumps(data, indent=2, default=default))
    partial.replace(path)


# --------------------------------------------------------------------------- loading

def load_results(sweep_dir):
    """One dict per evaluated run (without per-episode rows), in sweep order."""
    rows = []
    for path in sorted(Path(sweep_dir).glob(f"*/seed_*/{EVAL_FILE}")):
        data = json.loads(path.read_text())
        data.pop("episodes", None)
        data["run_dir"] = str(path.parent)
        rows.append(data)
    return _in_sweep_order(rows)


def load_episodes(sweep_dir):
    """Per-episode evaluation rows, each tagged with its reward, encoder and run seed."""
    rows = []
    for path in sorted(Path(sweep_dir).glob(f"*/seed_*/{EVAL_FILE}")):
        data = json.loads(path.read_text())
        for episode in data.get("episodes", []):
            rows.append({"reward": data["reward"], "encoder": data["encoder"], "run_seed": data["seed"], **episode})
    return rows


def load_training_logs(sweep_dir):
    """Training logs per run: dicts with reward, encoder, seed, complete flag and logs.

    Unfinished runs use their latest checkpoint, so curves appear while a sweep runs.
    """
    runs = []
    for directory in sorted(Path(sweep_dir).glob("*__*/seed_*")):
        source = directory / FINAL_CHECKPOINT
        complete = source.exists()
        if not complete:
            checkpoints = list_checkpoints(directory / "checkpoints")
            if not checkpoints:
                continue
            source = checkpoints[-1][1]
        with open(source, "rb") as handle:
            logs = pickle.load(handle)["logs"]
        reward, encoder = directory.parent.name.split("__", 1)
        runs.append({
            "reward": reward, "encoder": encoder, "seed": int(directory.name.split("_", 1)[1]),
            "complete": complete, "logs": logs,
        })
    return _in_sweep_order(runs)


def available_checkpoints(sweep_dir, reward_name, encoder_name, seed):
    """[(steps, path)] for one run's in-training checkpoints, oldest first."""
    return list_checkpoints(run_dir(sweep_dir, reward_name, encoder_name, seed) / "checkpoints")


def load_run(sweep_dir, reward_name, encoder_name, seed, steps=None):
    """Load a TrainingRun: the final policy, or the checkpoint closest to `steps`."""
    directory = run_dir(sweep_dir, reward_name, encoder_name, seed)
    if steps is None:
        final = directory / FINAL_CHECKPOINT
        if not final.exists():
            raise FileNotFoundError(f"{final} does not exist; pass steps= to load a checkpoint")
        return load_checkpoint(final)
    checkpoints = list_checkpoints(directory / "checkpoints")
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {directory / 'checkpoints'}")
    closest_steps, path = min(checkpoints, key=lambda item: abs(item[0] - steps))
    if closest_steps != steps:
        print(f"Loading the closest checkpoint, at {closest_steps:,} steps")
    return load_checkpoint(path)


def evaluate_checkpoints(sweep_dir, reward_name, encoder_name, seed, episodes=20, first_seed=10_000):
    """Re-evaluate every in-training checkpoint of one run; one summary row per checkpoint."""
    rows = []
    for steps, path in available_checkpoints(sweep_dir, reward_name, encoder_name, seed):
        summary, _ = evaluate_grasp_policy(load_checkpoint(path), episodes, first_seed)
        summary.pop("success_by_object")
        rows.append({"steps": steps, **summary})
        print(f"{steps:>10,} steps: success {summary['success_rate']:.1%}", flush=True)
    return rows


def summarize(results, metric="success_rate"):
    """Mean, min and max of a metric over seeds for each variant, best first."""
    groups = {}
    for row in results:
        value = row.get(metric)
        if value is not None:
            groups.setdefault((row["reward"], row["encoder"]), []).append(float(value))
    table = [
        {"reward": reward, "encoder": encoder, "seeds": len(values),
         "mean": float(np.nanmean(values)), "min": float(np.nanmin(values)), "max": float(np.nanmax(values))}
        for (reward, encoder), values in groups.items()
    ]
    return sorted(table, key=lambda row: -row["mean"] if np.isfinite(row["mean"]) else np.inf)


def print_summary(results, metric="success_rate", percent=True):
    table = summarize(results, metric)
    fmt = (lambda v: f"{v:6.1%}") if percent else (lambda v: f"{v:8.2f}")
    print(f"{metric} by variant (mean over seeds, [min, max])")
    print(f"{'reward':<16}{'encoder':<18}{'seeds':>5}  {'mean':>8}  range")
    for row in table:
        print(f"{row['reward']:<16}{row['encoder']:<18}{row['seeds']:>5}  {fmt(row['mean']):>8}  "
              f"[{fmt(row['min']).strip()}, {fmt(row['max']).strip()}]")


def _in_sweep_order(rows):
    reward_rank = {name: index for index, name in enumerate(REWARDS)}
    encoder_rank = {name: index for index, name in enumerate(ENCODERS)}
    return sorted(rows, key=lambda row: (
        reward_rank.get(row["reward"], len(reward_rank)), row["reward"],
        encoder_rank.get(row["encoder"], len(encoder_rank)), row["encoder"],
        row["seed"],
    ))

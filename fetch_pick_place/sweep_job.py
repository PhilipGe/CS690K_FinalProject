"""Run a sweep as a detached background job that outlives the notebook and its kernel.

    start_sweep(...)    launch the job and return once it holds the lock
    print_sweep_status  report progress from files on disk (works from any kernel)
    stop_sweep(...)     ask the job to stop; the interrupted run restarts on relaunch

Only one sweep runs at a time. The job holds an exclusive flock on the lock file
(default runs/.sweep.lock) for its whole life; the OS releases it when the
process exits for any reason, so a crash never leaves a stale lock. Keep the
lock file on a local disk: flock is not reliable across hosts on NFS.

Files written in the sweep directory:
    sweep.log        stdout and stderr of every launch, appended
    job_status.json  state, current run, counts and run durations, updated per run
    job_spec.pkl     the settings the job was launched with
"""

import fcntl
import json
import os
import pickle
import signal
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = PROJECT_ROOT / "runs" / ".sweep.lock"
LOG_FILE = "sweep.log"
STATUS_FILE = "job_status.json"
SPEC_FILE = "job_spec.pkl"


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path, data):
    partial = Path(str(path) + ".partial")
    partial.write_text(json.dumps(data, indent=2, default=str))
    partial.replace(path)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def lock_holder(lock_path=None):
    """Return the running job's lock record, or None when no sweep is running."""
    lock_path = Path(lock_path or DEFAULT_LOCK)
    if not lock_path.exists():
        return None
    fd = os.open(lock_path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return json.loads(lock_path.read_text() or "{}")
            except json.JSONDecodeError:
                return {"pid": None, "note": "lock held; record not written yet"}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- launching

def start_sweep(
    sweep_dir, variants, base_config, *, seeds=(0, 1, 2), backend="local", ray_address=None,
    eval_episodes=50, eval_first_seed=10_000, full_task_episodes=5, lock_path=None, wait_seconds=30,
):
    """Launch run_sweep in a detached process and return its pid (None if not started).

    Returns immediately when a sweep is already running. A relaunch of a finished
    or stopped sweep skips evaluated runs, so it retries only failed and missing ones.
    """
    sweep_dir = Path(sweep_dir).resolve()
    lock_path = Path(lock_path or DEFAULT_LOCK).resolve()
    holder = lock_holder(lock_path)
    if holder is not None:
        print(f"Not started: a sweep is already running (pid {holder.get('pid')}, "
              f"{holder.get('sweep_dir')}, since {holder.get('started_at')}).")
        print("Use print_sweep_status() to follow it or stop_sweep() to stop it.")
        return None

    sweep_dir.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "sweep_dir": str(sweep_dir), "lock_path": str(lock_path), "variants": list(variants),
        "base_config": base_config, "seeds": tuple(seeds), "backend": backend,
        "ray_address": ray_address, "eval_episodes": eval_episodes,
        "eval_first_seed": eval_first_seed, "full_task_episodes": full_task_episodes,
    }
    spec_path = sweep_dir / SPEC_FILE
    with open(spec_path, "wb") as handle:
        pickle.dump(spec, handle, protocol=pickle.HIGHEST_PROTOCOL)

    log_path = sweep_dir / LOG_FILE
    with open(log_path, "a") as log:
        log.write(f"\n##### launch at {_now()} on {socket.gethostname()} #####\n")
        log.flush()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "fetch_pick_place.sweep_job", str(spec_path)],
            cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, env=env,  # Own session: survives kernel exit and logout.
        )

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            print(f"The sweep job exited immediately (code {process.returncode}). Last log lines:")
            print(_tail(log_path, 20))
            return None
        holder = lock_holder(lock_path)
        if holder is not None and holder.get("pid") == process.pid:
            print(f"Sweep started in the background: pid {process.pid}\n  log: {log_path}")
            return process.pid
        time.sleep(0.2)
    print(f"Sweep job pid {process.pid} launched but has not taken the lock yet; check print_sweep_status().")
    return process.pid


def stop_sweep(lock_path=None, timeout=120):
    """Send SIGTERM to the running job and wait for it to release the lock."""
    holder = lock_holder(lock_path)
    if holder is None or not holder.get("pid"):
        print("No sweep is running.")
        return False
    pid = holder["pid"]
    try:
        os.killpg(pid, signal.SIGTERM)  # The job leads its own process group.
    except ProcessLookupError:
        os.kill(pid, signal.SIGTERM)
    print(f"Sent SIGTERM to sweep job {pid}; waiting for it to stop", end="", flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if lock_holder(lock_path) is None:
            print("\nStopped. The run in progress will restart from scratch on the next start_sweep().")
            return True
        print(".", end="", flush=True)
        time.sleep(2)
    print(f"\nStill running after {timeout}s. Check the log, or run os.killpg({pid}, signal.SIGKILL).")
    return False


# --------------------------------------------------------------------------- status

def sweep_status(sweep_dir, lock_path=None, log_lines=12):
    """Collect the job state from the lock, job_status.json, the run directories and the log."""
    from .experiment import ERROR_FILE, EVAL_FILE
    from .checkpoints import list_checkpoints

    sweep_dir = Path(sweep_dir).resolve()
    holder = lock_holder(lock_path)
    job = _read_json(sweep_dir / STATUS_FILE) or {}
    running_here = holder is not None and holder.get("sweep_dir") == str(sweep_dir)

    if running_here:
        state = "running"
    elif holder is not None:
        state = f"idle here; another sweep is running ({holder.get('sweep_dir')})"
    elif job.get("state") == "running":
        state = "died (the job exited without recording why; see the log)"
    else:
        state = job.get("state", "never started")

    evaluated = sum(1 for _ in sweep_dir.glob(f"*/seed_*/{EVAL_FILE}"))
    failed_on_disk = sum(
        1 for path in sweep_dir.glob(f"*/seed_*/{ERROR_FILE}") if not (path.parent / EVAL_FILE).exists()
    )
    total = job.get("total")
    if total is None:
        sweep_meta = _read_json(sweep_dir / "sweep.json")
        total = len(sweep_meta["variants"]) * len(sweep_meta["seeds"]) if sweep_meta else None

    current = job.get("current") if running_here else None
    current_info = None
    if current:
        checkpoints = list_checkpoints(Path(current["run_dir"]) / "checkpoints")
        current_info = {
            **current,
            "elapsed_min": (time.time() - current["started_epoch"]) / 60,
            "latest_checkpoint_steps": checkpoints[-1][0] if checkpoints else None,
            "latest_training_line": _last_matching(sweep_dir / LOG_FILE, "Steps ", after=current["label"]),
        }

    durations = job.get("run_minutes", [])
    eta_hours = None
    if running_here and durations and total is not None:
        remaining = max(total - evaluated - len(job.get("failed", [])), 0)
        eta_hours = sum(durations) / len(durations) * remaining / 60
        if current_info:
            eta_hours = max(eta_hours - current_info["elapsed_min"] / 60, 0.0)

    return {
        "state": state,
        "sweep_dir": str(sweep_dir),
        "pid": holder.get("pid") if running_here else job.get("pid"),
        "host": job.get("host"),
        "started_at": job.get("started_at"),
        "updated_at": job.get("updated_at"),
        "ended_at": job.get("ended_at"),
        "total_runs": total,
        "evaluated_runs": evaluated,
        "failed_runs_on_disk": failed_on_disk,
        "failed_this_launch": job.get("failed", []),
        "mean_run_minutes": sum(durations) / len(durations) if durations else None,
        "eta_hours": eta_hours,
        "current": current_info,
        "error": job.get("error"),
        "log_tail": _tail(sweep_dir / LOG_FILE, log_lines),
    }


def print_sweep_status(sweep_dir, lock_path=None, log_lines=12):
    status = sweep_status(sweep_dir, lock_path, log_lines)
    print(f"Sweep:   {status['sweep_dir']}")
    print(f"State:   {status['state']}" + (f"  (pid {status['pid']}, host {status['host']})" if status["pid"] else ""))
    if status["started_at"]:
        print(f"Started: {status['started_at']}   last update: {status['updated_at']}"
              + (f"   ended: {status['ended_at']}" if status["ended_at"] else ""))
    if status["total_runs"] is not None:
        print(f"Runs:    {status['evaluated_runs']}/{status['total_runs']} evaluated, "
              f"{status['failed_runs_on_disk']} failed (error.txt without eval.json)")
    if status["mean_run_minutes"] is not None:
        line = f"Timing:  {status['mean_run_minutes']:.1f} min per run this launch"
        if status["eta_hours"] is not None:
            line += f", about {status['eta_hours']:.1f} h left"
        print(line)
    current = status["current"]
    if current:
        print(f"Now:     [{current['index']}/{current['total']}] {current['label']}, "
              f"{current['elapsed_min']:.1f} min in")
        if current["latest_checkpoint_steps"] is not None:
            print(f"         latest checkpoint at {current['latest_checkpoint_steps']:,} steps")
        if current["latest_training_line"]:
            print(f"         {current['latest_training_line'].strip()}")
    for label in status["failed_this_launch"]:
        print(f"Failed:  {label}")
    if status["error"]:
        print(f"Job error:\n{status['error']}")
    if status["log_tail"]:
        print(f"\n--- last lines of {LOG_FILE} ---\n{status['log_tail']}")
    return status


def _tail(path, lines):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(size - 64_000, 0))
            text = handle.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _last_matching(path, prefix, after=None):
    """Last log line starting with prefix, only after the last line containing `after`."""
    text = _tail(path, 400)
    lines = text.splitlines()
    if after is not None:
        marks = [i for i, line in enumerate(lines) if after in line]
        lines = lines[marks[-1] + 1:] if marks else []
    matches = [line for line in lines if line.startswith(prefix)]
    return matches[-1] if matches else None


# --------------------------------------------------------------------------- job process

def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(spec_path):
    from .experiment import run_sweep

    with open(spec_path, "rb") as handle:
        spec = pickle.load(handle)
    sweep_dir = Path(spec["sweep_dir"])
    lock_path = Path(spec["lock_path"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    # lock_holder() probes the lock for an instant, so retry briefly before
    # concluding that another sweep owns it.
    deadline = time.monotonic() + 5.0
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() > deadline:
                os.close(fd)
                print(f"Another sweep holds {lock_path}; exiting.", flush=True)
                return 3
            time.sleep(0.1)

    record = {
        "pid": os.getpid(), "host": socket.gethostname(), "sweep_dir": str(sweep_dir),
        "started_at": _now(), "log": str(sweep_dir / LOG_FILE),
    }
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps(record).encode())
    os.fsync(fd)

    signal.signal(signal.SIGTERM, _raise_interrupt)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    status = {
        **record, "state": "running", "updated_at": _now(), "ended_at": None,
        "total": len(spec["variants"]) * len(spec["seeds"]), "current": None,
        "failed": [], "run_minutes": [], "error": None,
    }
    status_path = sweep_dir / STATUS_FILE
    _write_json(status_path, status)

    def on_event(event):
        kind = event["event"]
        if kind == "started":
            status["current"] = {**{k: event[k] for k in ("label", "index", "total", "run_dir")},
                                 "started_at": _now(), "started_epoch": time.time()}
        elif kind in ("finished", "failed") and status["current"]:
            if kind == "finished":
                status["run_minutes"].append((time.time() - status["current"]["started_epoch"]) / 60)
            else:
                status["failed"].append(event["label"])
            status["current"] = None
        status["updated_at"] = _now()
        _write_json(status_path, status)

    code = 0
    try:
        print(f"Sweep job {os.getpid()} holds {lock_path}", flush=True)
        run_sweep(
            sweep_dir, spec["variants"], spec["base_config"], seeds=spec["seeds"],
            backend=spec["backend"], ray_address=spec["ray_address"],
            eval_episodes=spec["eval_episodes"], eval_first_seed=spec["eval_first_seed"],
            full_task_episodes=spec["full_task_episodes"], on_event=on_event,
        )
        status["state"] = "finished"
    except KeyboardInterrupt:
        status["state"] = "stopped"
        print("\nSweep job stopped by signal.", flush=True)
        code = 130
    except BaseException:
        status["state"] = "crashed"
        status["error"] = traceback.format_exc()
        print(status["error"], flush=True)
        code = 1
    finally:
        status["current"] = None
        status["ended_at"] = status["updated_at"] = _now()
        _write_json(status_path, status)
        os.close(fd)  # Releases the lock.
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

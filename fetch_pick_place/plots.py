"""Plots used by the training and scripted-baseline notebook."""

import numpy as np

from .env import FetchPickAndPlaceEnv


def plot_scripted_episode(episode):
    import matplotlib.pyplot as plt

    phases = episode.recording.phase_names
    steps = np.arange(len(phases))
    phase_names = list(dict.fromkeys(phases))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, ax = plt.subplots(figsize=(9, 4))
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            color = colors[phase_names.index(phases[start])]
            label = phases[start] if phases[start] not in ax.get_legend_handles_labels()[1] else None
            ax.axvspan(start - 0.5, i - 0.5, color=color, alpha=0.2, label=label)
            start = i

    ax.plot(steps, episode.distances, color="k", lw=2, label="‖object − goal‖")
    ax.axhline(FetchPickAndPlaceEnv.distance_threshold, ls="--", color="r", label="success threshold")
    ax.set(xlabel="step", ylabel="distance [m]", title="Fetch Pick and Place")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_training(run):
    import matplotlib.pyplot as plt

    steps = [row["steps"] for row in run.logs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(steps, [row["return"] for row in run.logs])
    axes[0].set(ylabel="Mean episode return", xlabel="Environment steps")
    axes[1].plot(steps, [row["final_success"] for row in run.logs])
    axes[1].set(ylabel="Final success rate", xlabel="Environment steps", ylim=(0, 1))
    fig.tight_layout()
    plt.show()

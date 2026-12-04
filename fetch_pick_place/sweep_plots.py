"""Matplotlib figures comparing the reward x encoder sweep.

Encoders always get the same colour (fixed categorical order, never by rank),
so a filtered or partial sweep does not repaint the survivors.
"""

import numpy as np

from .experiment import ENCODERS, REWARDS

# Validated categorical slots (blue, orange, aqua, yellow, magenta) in fixed order.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SEQUENTIAL_BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"
GRID, BASELINE = "#e7e7e7", "#c2c2c2"

METRIC_LABELS = {
    "success_rate": "Grasp success (eval)",
    "lift_rate": "Lift rate (eval)",
    "mean_adjust_steps": "Mean ADJUST steps before handoff",
    "median_handoff_force_n": "Median pad force at handoff (N)",
    "median_lift_drift_mm": "Median object drift during lift (mm)",
    "median_lift_tilt_deg": "Median object tilt during lift (deg)",
    "full_task_objects_placed": "Objects placed in full task (of 6)",
    "final_success": "Grasp success (training, last 100 episodes)",
    "return": "Episode return (training)",
}


def encoder_colors(encoder_names=None):
    names = list(ENCODERS) if encoder_names is None else list(encoder_names)
    extra = [name for name in names if name not in ENCODERS]
    ordered = list(ENCODERS) + extra
    if len(ordered) > len(SERIES_COLORS):
        raise ValueError("More than 8 encoders: facet them instead of adding colours")
    return {name: SERIES_COLORS[ordered.index(name)] for name in names}


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT_PRIMARY)


def _ordered(names, reference):
    return [name for name in reference if name in names] + sorted(set(names) - set(reference))


def plot_training_curves(training_logs, metric="final_success", rewards=None, encoders=None):
    """Small multiples, one per reward; one line per encoder (mean over seeds, min-max band)."""
    import matplotlib.pyplot as plt

    rewards = _ordered({run["reward"] for run in training_logs}, REWARDS) if rewards is None else rewards
    encoders = _ordered({run["encoder"] for run in training_logs}, ENCODERS) if encoders is None else encoders
    colors = encoder_colors(encoders)
    fig, axes = plt.subplots(1, len(rewards), figsize=(3.2 * len(rewards), 3.2), sharex=True,
                             sharey=metric == "final_success", squeeze=False)
    for ax, reward in zip(axes[0], rewards):
        _style(ax)
        for encoder in encoders:
            runs = [run["logs"] for run in training_logs
                    if run["reward"] == reward and run["encoder"] == encoder and run["logs"]]
            if not runs:
                continue
            length = min(len(logs) for logs in runs)
            steps = np.array([row["steps"] for row in runs[0][:length]])
            values = np.array([[row[metric] for row in logs[:length]] for logs in runs], dtype=float)
            mean = np.nanmean(values, axis=0)
            color = colors[encoder]
            if len(runs) > 1:
                ax.fill_between(steps, np.nanmin(values, axis=0), np.nanmax(values, axis=0),
                                color=color, alpha=0.15, linewidth=0)
            ax.plot(steps, mean, color=color, linewidth=2, label=f"{encoder} (n={len(runs)})")
        ax.set_title(reward, fontsize=10, loc="left")
        ax.set_xlabel("Environment steps", fontsize=8)
        if metric == "final_success":
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0][0].set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8)
    handles = [plt.Line2D([], [], color=colors[name], linewidth=2) for name in encoders]
    fig.legend(handles, encoders, loc="upper center", ncol=len(encoders), frameon=False,
               fontsize=8, labelcolor=TEXT_SECONDARY, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(f"{METRIC_LABELS.get(metric, metric)}: mean over seeds, band = min to max",
                 fontsize=10, color=TEXT_PRIMARY, y=1.13, x=0.01, ha="left")
    fig.tight_layout()
    plt.show()


def plot_heatmap(results, metric="success_rate", percent=None):
    """Reward (rows) x encoder (columns) grid of a metric's mean over seeds, values printed in cells."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    percent = metric in ("success_rate", "lift_rate") if percent is None else percent
    rewards = _ordered({row["reward"] for row in results}, REWARDS)
    encoders = _ordered({row["encoder"] for row in results}, ENCODERS)
    grid_mean = np.full((len(rewards), len(encoders)), np.nan)
    counts = np.zeros_like(grid_mean, dtype=int)
    for i, reward in enumerate(rewards):
        for j, encoder in enumerate(encoders):
            values = [row[metric] for row in results
                      if row["reward"] == reward and row["encoder"] == encoder and row.get(metric) is not None]
            values = np.asarray(values, dtype=float)
            if len(values) and np.isfinite(values).any():
                grid_mean[i, j] = np.nanmean(values)
                counts[i, j] = int(np.isfinite(values).sum())

    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)
    cmap.set_bad("#f3f3f3")
    fig, ax = plt.subplots(figsize=(1.35 * len(encoders) + 2.2, 0.62 * len(rewards) + 1.4))
    limits = (0, 1) if percent else (np.nanmin(grid_mean), np.nanmax(grid_mean))
    image = ax.imshow(np.ma.masked_invalid(grid_mean), cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="auto")
    for i in range(len(rewards)):
        for j in range(len(encoders)):
            value = grid_mean[i, j]
            if not np.isfinite(value):
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=TEXT_SECONDARY)
                continue
            share = (value - limits[0]) / (limits[1] - limits[0]) if limits[1] > limits[0] else 0.0
            text = f"{value:.0%}" if percent else f"{value:.3g}"
            ax.text(j, i, f"{text}\nn={counts[i, j]}", ha="center", va="center", fontsize=8,
                    color="white" if share > 0.55 else TEXT_PRIMARY)
    ax.set_xticks(range(len(encoders)), encoders, rotation=20, ha="right", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(range(len(rewards)), rewards, fontsize=8, color=TEXT_SECONDARY)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(encoders)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rewards)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("State encoding", fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylabel("Reward", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)}: mean over seeds", fontsize=10, loc="left", color=TEXT_PRIMARY)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY, length=0)
    if percent:
        bar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    plt.show()


def plot_seed_spread(results, metric="success_rate"):
    """One panel per reward: each encoder's per-seed values as dots, with the mean as a bar."""
    import matplotlib.pyplot as plt

    rewards = _ordered({row["reward"] for row in results}, REWARDS)
    encoders = _ordered({row["encoder"] for row in results}, ENCODERS)
    colors = encoder_colors(encoders)
    percent = metric in ("success_rate", "lift_rate")
    fig, axes = plt.subplots(1, len(rewards), figsize=(3.0 * len(rewards), 3.0), sharey=True, squeeze=False)
    for ax, reward in zip(axes[0], rewards):
        _style(ax)
        for j, encoder in enumerate(encoders):
            values = np.asarray([row[metric] for row in results if row["reward"] == reward
                                 and row["encoder"] == encoder and row.get(metric) is not None], dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            ax.bar(j, values.mean(), width=0.6, color=colors[encoder], alpha=0.35, linewidth=0)
            jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else [0.0]
            ax.scatter(j + np.asarray(jitter), values, s=28, color=colors[encoder],
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xticks(range(len(encoders)), encoders, rotation=35, ha="right", fontsize=7)
        ax.set_title(reward, fontsize=10, loc="left")
        if percent:
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0][0].set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8)
    fig.suptitle(f"{METRIC_LABELS.get(metric, metric)}: dots are seeds, bars are means",
                 fontsize=10, color=TEXT_PRIMARY, x=0.01, ha="left")
    fig.tight_layout()
    plt.show()


def plot_checkpoint_progress(rows, metric="success_rate"):
    """Line of an evaluation metric against training steps for re-evaluated checkpoints."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3))
    _style(ax)
    steps = [row["steps"] for row in rows]
    ax.plot(steps, [row[metric] for row in rows], color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=5)
    ax.set_xlabel("Environment steps at checkpoint", fontsize=8)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8)
    if metric in ("success_rate", "lift_rate"):
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    plt.show()

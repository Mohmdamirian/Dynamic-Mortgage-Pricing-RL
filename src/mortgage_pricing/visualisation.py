"""Non-interactive charts for saved experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _moving_average(values: Sequence[float], window: int) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if len(data) < window:
        return data
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(data, kernel, mode="valid")


def plot_training_rewards(
    rewards: Sequence[float], output_path: Path
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    episodes = np.arange(1, len(rewards) + 1)
    axis.plot(episodes, rewards, alpha=0.35, label="Episode reward")

    window = min(20, len(rewards))
    average = _moving_average(rewards, window)
    average_episodes = np.arange(window, len(rewards) + 1)
    axis.plot(
        average_episodes,
        average,
        linewidth=2,
        label=f"{window}-episode moving average",
    )
    axis.set(
        title="DQN training reward",
        xlabel="Episode",
        ylabel="Normalised cumulative reward",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_action_distribution(
    action_counts: Mapping[str, int], output_path: Path
) -> None:
    labels = [
        "DENY",
        "APPROVE_LOW_RATE",
        "APPROVE_HIGH_RATE",
    ]
    counts = [action_counts.get(label, 0) for label in labels]

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        ["Deny", "Approve: low", "Approve: high"],
        counts,
        color=["#5B6472", "#2A9D8F", "#E9C46A"],
    )
    axis.set(
        title="Greedy policy action distribution",
        xlabel="Action",
        ylabel="Selections",
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

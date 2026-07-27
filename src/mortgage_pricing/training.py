"""Training and evaluation orchestration for the mortgage-pricing DQN."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .agent import DQNAgent
from .environment import MortgageAction, MortgagePricingEnv
from .visualisation import plot_action_distribution, plot_training_rewards


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 300
    steps_per_episode: int = 50
    evaluation_episodes: int = 30
    batch_size: int = 64
    target_update_interval: int = 100
    seed: int = 42

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if name == "seed":
                continue
            if value < 1:
                raise ValueError(f"{name} must be at least 1")


def train(config: TrainingConfig) -> tuple[DQNAgent, dict[str, Any]]:
    config.validate()
    environment = MortgagePricingEnv(
        horizon=config.steps_per_episode, seed=config.seed
    )
    agent = DQNAgent(
        environment.state_size, environment.action_size, seed=config.seed
    )

    episode_rewards: list[float] = []
    losses: list[float] = []
    global_step = 0

    for _ in range(config.episodes):
        state = environment.reset()
        total_reward = 0.0

        for _ in range(config.steps_per_episode):
            action = agent.act(state, explore=True)
            next_state, reward, done, _ = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.learn(config.batch_size)
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward
            global_step += 1

            if global_step % config.target_update_interval == 0:
                agent.update_target_network()
            if done:
                break

        episode_rewards.append(total_reward)

    metrics: dict[str, Any] = {
        "episode_rewards": episode_rewards,
        "mean_training_reward": float(np.mean(episode_rewards)),
        "final_20_episode_mean": float(np.mean(episode_rewards[-20:])),
        "mean_loss": float(np.mean(losses)) if losses else None,
        "final_epsilon": agent.epsilon,
        "training_steps": global_step,
    }
    return agent, metrics


def evaluate(
    agent: DQNAgent, config: TrainingConfig
) -> dict[str, Any]:
    environment = MortgagePricingEnv(
        horizon=config.steps_per_episode, seed=config.seed + 1
    )
    episode_rewards: list[float] = []
    actions: Counter[str] = Counter()
    defaults = 0

    for _ in range(config.evaluation_episodes):
        state = environment.reset()
        total_reward = 0.0

        for _ in range(config.steps_per_episode):
            action_index = agent.act(state, explore=False)
            state, reward, done, info = environment.step(action_index)
            actions[MortgageAction(action_index).name] += 1
            defaults += int(info["defaulted"])
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)

    return {
        "episode_rewards": episode_rewards,
        "mean_reward": float(np.mean(episode_rewards)),
        "reward_standard_deviation": float(np.std(episode_rewards)),
        "action_counts": dict(actions),
        "defaults": defaults,
    }


def run_experiment(
    config: TrainingConfig, output_directory: Path
) -> dict[str, Any]:
    output_directory.mkdir(parents=True, exist_ok=True)
    agent, training_metrics = train(config)
    evaluation_metrics = evaluate(agent, config)

    results = {
        "configuration": asdict(config),
        "training": training_metrics,
        "evaluation": evaluation_metrics,
        "notice": (
            "Synthetic educational experiment; not validated for lending use."
        ),
    }
    metrics_path = output_directory / "metrics.json"
    metrics_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    agent.save(str(output_directory / "model.pt"))
    plot_training_rewards(
        training_metrics["episode_rewards"],
        output_directory / "training_rewards.png",
    )
    plot_action_distribution(
        evaluation_metrics["action_counts"],
        output_directory / "evaluation_actions.png",
    )
    return results

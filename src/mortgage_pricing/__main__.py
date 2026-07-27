"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .training import TrainingConfig, run_experiment


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a DQN in the synthetic mortgage-pricing MDP."
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps-per-episode", type=int, default=50)
    parser.add_argument("--evaluation-episodes", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-update-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/runs/latest")
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    config = TrainingConfig(
        episodes=arguments.episodes,
        steps_per_episode=arguments.steps_per_episode,
        evaluation_episodes=arguments.evaluation_episodes,
        batch_size=arguments.batch_size,
        target_update_interval=arguments.target_update_interval,
        seed=arguments.seed,
    )
    results = run_experiment(config, arguments.output_dir)
    evaluation = results["evaluation"]
    print(f"Results saved to {arguments.output_dir}")
    print(f"Evaluation mean reward: {evaluation['mean_reward']:.6f}")
    print(f"Evaluation action counts: {evaluation['action_counts']}")


if __name__ == "__main__":
    main()

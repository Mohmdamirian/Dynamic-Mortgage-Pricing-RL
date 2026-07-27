"""Deep Q-Network agent with experience replay and a target network."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn


class QNetwork(nn.Module):
    """Two-hidden-layer network used by the original project design."""

    def __init__(self, state_size: int, action_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 24),
            nn.ReLU(),
            nn.Linear(24, 24),
            nn.ReLU(),
            nn.Linear(24, action_size),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.layers(states)


@dataclass(frozen=True)
class Experience:
    state: NDArray[np.float32]
    action: int
    reward: float
    next_state: NDArray[np.float32]
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self._memory: deque[Experience] = deque(maxlen=capacity)
        self._random = random.Random(seed)

    def append(self, experience: Experience) -> None:
        self._memory.append(experience)

    def sample(self, batch_size: int) -> list[Experience]:
        return self._random.sample(self._memory, batch_size)

    def __len__(self) -> int:
        return len(self._memory)


class DQNAgent:
    """DQN learner for a discrete action space."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        *,
        seed: int = 42,
        learning_rate: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        replay_capacity: int = 10_000,
    ) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self._rng = np.random.default_rng(seed)

        self.online_network = QNetwork(state_size, action_size)
        self.target_network = QNetwork(state_size, action_size)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=learning_rate
        )
        self.loss_function = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(replay_capacity, seed)

    def act(self, state: NDArray[np.float32], explore: bool = True) -> int:
        if explore and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.action_size))

        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_network(state_tensor)
        return int(q_values.argmax(dim=1).item())

    def remember(
        self,
        state: NDArray[np.float32],
        action: int,
        reward: float,
        next_state: NDArray[np.float32],
        done: bool,
    ) -> None:
        self.memory.append(
            Experience(
                state=np.asarray(state, dtype=np.float32).copy(),
                action=action,
                reward=reward,
                next_state=np.asarray(next_state, dtype=np.float32).copy(),
                done=done,
            )
        )

    def learn(self, batch_size: int) -> float | None:
        if len(self.memory) < batch_size:
            return None

        experiences = self.memory.sample(batch_size)
        states = torch.as_tensor(
            np.stack([item.state for item in experiences]), dtype=torch.float32
        )
        actions = torch.as_tensor(
            [item.action for item in experiences], dtype=torch.int64
        ).unsqueeze(1)
        rewards = torch.as_tensor(
            [item.reward for item in experiences], dtype=torch.float32
        )
        next_states = torch.as_tensor(
            np.stack([item.next_state for item in experiences]),
            dtype=torch.float32,
        )
        dones = torch.as_tensor(
            [item.done for item in experiences], dtype=torch.float32
        )

        predicted = self.online_network(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_values = self.target_network(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_values * (1.0 - dones)

        loss = self.loss_function(predicted, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.epsilon = max(
            self.epsilon_min, self.epsilon * self.epsilon_decay
        )
        return float(loss.item())

    def update_target_network(self) -> None:
        self.target_network.load_state_dict(self.online_network.state_dict())

    def save(self, path: str) -> None:
        torch.save(self.online_network.state_dict(), path)

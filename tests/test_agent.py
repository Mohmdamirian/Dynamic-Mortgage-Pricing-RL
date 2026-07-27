import unittest

import numpy as np
import torch

from mortgage_pricing.agent import DQNAgent


class DQNAgentTests(unittest.TestCase):
    def test_greedy_action_is_valid(self) -> None:
        agent = DQNAgent(state_size=4, action_size=3, seed=13)
        state = np.zeros(4, dtype=np.float32)

        action = agent.act(state, explore=False)

        self.assertIn(action, range(3))

    def test_learning_updates_online_network(self) -> None:
        agent = DQNAgent(state_size=4, action_size=3, seed=17)
        before = [
            parameter.detach().clone()
            for parameter in agent.online_network.parameters()
        ]

        for index in range(8):
            state = np.full(4, index / 10.0, dtype=np.float32)
            next_state = np.full(4, (index + 1) / 10.0, dtype=np.float32)
            agent.remember(
                state,
                index % 3,
                reward=0.01 * index,
                next_state=next_state,
                done=index == 7,
            )

        loss = agent.learn(batch_size=8)
        after = list(agent.online_network.parameters())

        self.assertIsNotNone(loss)
        self.assertTrue(
            any(
                not torch.equal(previous, current)
                for previous, current in zip(before, after)
            )
        )


if __name__ == "__main__":
    unittest.main()

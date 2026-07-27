import unittest

import numpy as np

from mortgage_pricing.environment import (
    MortgageAction,
    MortgagePricingEnv,
    MortgageState,
)


class MortgagePricingEnvironmentTests(unittest.TestCase):
    def test_reset_returns_bounded_four_feature_state(self) -> None:
        environment = MortgagePricingEnv(seed=7)
        state = environment.reset()

        self.assertEqual(state.shape, (4,))
        self.assertEqual(state.dtype, np.float32)
        self.assertTrue(np.all(state >= 0.0))
        self.assertTrue(np.all(state <= 1.0))

    def test_seeded_environments_are_reproducible(self) -> None:
        first = MortgagePricingEnv(seed=11)
        second = MortgagePricingEnv(seed=11)

        np.testing.assert_allclose(first.reset(), second.reset())
        result_one = first.step(MortgageAction.APPROVE_LOW_RATE)
        result_two = second.step(MortgageAction.APPROVE_LOW_RATE)

        np.testing.assert_allclose(result_one[0], result_two[0])
        self.assertAlmostEqual(result_one[1], result_two[1])
        self.assertEqual(result_one[2], result_two[2])

    def test_denial_does_not_charge_expected_credit_loss(self) -> None:
        environment = MortgagePricingEnv(seed=3)
        environment.reset(
            MortgageState(
                ltv=1.20,
                income=30_000.0,
                credit_score=450.0,
                repayment_status=1,
            )
        )

        _, reward, _, info = environment.step(MortgageAction.DENY)

        self.assertEqual(reward, -0.001)
        self.assertEqual(info["interest_income"], 0.0)
        self.assertEqual(info["expected_loss"], 0.0)
        self.assertFalse(info["approved"])

    def test_approval_exposes_reward_components(self) -> None:
        environment = MortgagePricingEnv(seed=5)
        environment.reset(
            MortgageState(
                ltv=0.70,
                income=80_000.0,
                credit_score=760.0,
                repayment_status=0,
            )
        )

        _, reward, _, info = environment.step(
            MortgageAction.APPROVE_LOW_RATE
        )

        self.assertTrue(np.isfinite(reward))
        self.assertGreater(info["interest_income"], 0.0)
        self.assertGreaterEqual(info["expected_loss"], 0.0)
        self.assertTrue(info["approved"])

    def test_unknown_action_is_rejected(self) -> None:
        environment = MortgagePricingEnv(seed=1)
        with self.assertRaisesRegex(ValueError, "unknown mortgage action"):
            environment.step(99)


if __name__ == "__main__":
    unittest.main()

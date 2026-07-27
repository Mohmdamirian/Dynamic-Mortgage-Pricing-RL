"""Synthetic Markov Decision Process for mortgage pricing experiments."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray


class MortgageAction(IntEnum):
    """Discrete pricing decisions available to the agent."""

    DENY = 0
    APPROVE_LOW_RATE = 1
    APPROVE_HIGH_RATE = 2


@dataclass(frozen=True)
class MortgageState:
    """Observable state of the synthetic borrower."""

    ltv: float
    income: float
    credit_score: float
    repayment_status: int

    def normalised(self) -> NDArray[np.float32]:
        """Return a clipped feature vector on comparable numeric scales."""

        values = np.array(
            [
                (self.ltv - 0.50) / 1.00,
                (self.income - 20_000.0) / 130_000.0,
                (self.credit_score - 300.0) / 550.0,
                self.repayment_status / 2.0,
            ],
            dtype=np.float32,
        )
        return np.clip(values, 0.0, 1.0)


class MortgagePricingEnv:
    """Small synthetic environment with a Gym-like reset/step interface.

    The model is intentionally illustrative. Its transition probabilities and
    reward are not calibrated against real lending outcomes.
    """

    action_size = len(MortgageAction)
    state_size = 4

    def __init__(self, horizon: int = 50, seed: int | None = None) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        self.horizon = horizon
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self.state = self._sample_initial_state()

    def _sample_initial_state(self) -> MortgageState:
        return MortgageState(
            ltv=float(self._rng.uniform(0.55, 1.10)),
            income=float(self._rng.uniform(25_000.0, 120_000.0)),
            credit_score=float(self._rng.uniform(420.0, 820.0)),
            repayment_status=int(self._rng.choice([0, 1], p=[0.85, 0.15])),
        )

    def reset(
        self, state: MortgageState | None = None
    ) -> NDArray[np.float32]:
        """Start a new episode and return its normalised initial state."""

        self._step = 0
        self.state = state if state is not None else self._sample_initial_state()
        return self.state.normalised()

    def _default_probability(
        self, action: MortgageAction
    ) -> float:
        state = self.state
        high_rate_penalty = (
            0.35 if action == MortgageAction.APPROVE_HIGH_RATE else 0.0
        )
        logit = (
            -2.8
            + 2.8 * (state.ltv - 0.80)
            + 1.5 * ((650.0 - state.credit_score) / 200.0)
            + 1.2 * state.repayment_status
            + 0.5 * ((50_000.0 - state.income) / 50_000.0)
            + high_rate_penalty
        )
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))

    def _approved_reward(
        self, action: MortgageAction, default_probability: float
    ) -> tuple[float, float, float]:
        principal = max(self.state.ltv * 100_000.0, 1.0)
        annual_rate = (
            0.05 if action == MortgageAction.APPROVE_LOW_RATE else 0.08
        )
        monthly_interest = annual_rate * principal / 12.0
        expected_monthly_loss = (
            default_probability * 0.45 * principal / 12.0
        )
        reward = (monthly_interest - expected_monthly_loss) / principal
        return float(reward), float(monthly_interest), float(expected_monthly_loss)

    def _transition_borrower(
        self, approved: bool, default_probability: float
    ) -> tuple[MortgageState, bool]:
        state = self.state
        house_change = float(self._rng.normal(0.001, 0.015))
        income_change = float(self._rng.normal(0.0, 0.01))

        ltv = state.ltv
        if approved:
            ltv = (ltv * 0.995) / max(1.0 + house_change, 0.80)
        else:
            ltv = ltv / max(1.0 + house_change, 0.80)

        income = state.income * (1.0 + income_change)
        credit_change = float(self._rng.normal(1.5 if approved else 0.0, 7.0))
        credit_score = state.credit_score + credit_change

        defaulted = approved and bool(self._rng.random() < default_probability / 12.0)
        if defaulted:
            repayment_status = 2
        elif approved and self._rng.random() < min(default_probability, 0.65):
            repayment_status = 1
        else:
            repayment_status = 0

        next_state = MortgageState(
            ltv=float(np.clip(ltv, 0.50, 1.50)),
            income=float(np.clip(income, 20_000.0, 150_000.0)),
            credit_score=float(np.clip(credit_score, 300.0, 850.0)),
            repayment_status=repayment_status,
        )
        return next_state, defaulted

    def step(
        self, action: int | MortgageAction
    ) -> tuple[NDArray[np.float32], float, bool, dict[str, Any]]:
        """Apply one decision and return state, reward, terminal flag and info."""

        try:
            selected = MortgageAction(action)
        except ValueError as exc:
            raise ValueError(f"unknown mortgage action: {action}") from exc

        approved = selected != MortgageAction.DENY
        default_probability = self._default_probability(selected)

        if approved:
            reward, interest, expected_loss = self._approved_reward(
                selected, default_probability
            )
        else:
            reward = -0.001
            interest = 0.0
            expected_loss = 0.0

        next_state, defaulted = self._transition_borrower(
            approved, default_probability
        )
        self.state = next_state
        self._step += 1
        terminated = defaulted or self._step >= self.horizon

        info: dict[str, Any] = {
            "action": selected.name,
            "approved": approved,
            "default_probability": default_probability,
            "interest_income": interest,
            "expected_loss": expected_loss,
            "defaulted": defaulted,
        }
        return next_state.normalised(), reward, terminated, info

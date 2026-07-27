# Design notes

## Scope

This repository is a teaching and portfolio implementation of a sequential
mortgage-pricing problem. It is designed to demonstrate knowledge
representation through state/action modelling and policy learning through a
Deep Q-Network. It is not a calibrated financial model.

## MDP formulation

The environment is represented by:

- **State:** LTV, income, credit score and repayment status.
- **Actions:** deny, approve at a lower rate, or approve at a higher rate.
- **Transition:** stochastic changes to property value, income, credit score and
  repayment status.
- **Reward:** normalised monthly interest income minus expected credit loss for
  approved loans; denial has a small opportunity cost.
- **Terminal state:** a sampled default event or the configured episode horizon.

Continuous inputs are mapped to the interval `[0, 1]` before entering the
network. This avoids allowing income, whose raw values are much larger than the
other inputs, to dominate the optimisation numerically.

## DQN formulation

The online network approximates an action-value function:

```text
Q(state, action)
```

Training minimises the temporal-difference error between the selected online
Q-value and a target constructed with the separate target network:

```text
target = reward + gamma * max(target_Q(next_state)) * (1 - done)
```

Experience replay reduces correlation between consecutive transitions. The
target network is synchronised periodically to make bootstrapping more stable.

## Important differences from the submitted prototype

The original three-file prototype demonstrated the overall idea but:

- carried the final borrower state into the next episode;
- changed the `credit_score` dictionary key to `credit` after one transition;
- applied the risk cost even when a loan was denied;
- fed raw, differently scaled features into the network;
- described a target network in the report without implementing one;
- performed replay updates only after an episode; and
- displayed charts interactively without saving metrics or a checkpoint.

The portfolio edition corrects these behaviours and adds tests. Its output is
therefore a new experiment, not a reproduction of the report's recorded
figures.

## Assumptions and limitations

The probability equation, loss given default, interest rates and transition
distributions are illustrative assumptions. They have not been fitted to real
borrower outcomes. In particular:

- state variables omit macroeconomic and contractual factors;
- a repeated pricing decision for an evolving synthetic borrower is a
  simplified abstraction;
- there is no validation set or out-of-distribution stress test;
- reward optimisation does not assess legal or distributive fairness;
- no protected attributes are used, but omitted-variable and proxy bias remain
  possible; and
- a learned policy should never be interpreted as approval guidance.

Any real lending application would require regulated data governance,
calibration, explainability, fairness testing, human review and formal model
risk management.

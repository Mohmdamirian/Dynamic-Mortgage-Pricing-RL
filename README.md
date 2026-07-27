# Dynamic Mortgage Pricing with MDP and Deep Q-Networks

[![Python tests](https://github.com/Mohmdamirian/dynamic-mortgage-pricing-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/Mohmdamirian/dynamic-mortgage-pricing-rl/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C.svg)](https://pytorch.org/)

A reinforcement-learning prototype for sequential mortgage approval and
interest-rate decisions. The project represents the lending problem as a
Markov Decision Process (MDP) and uses a Deep Q-Network (DQN) to learn from a
synthetic borrower environment.

> This is an educational simulation, not a credit-scoring system or a tool for
> real lending decisions.

## Project overview

At each time step, the agent observes four state variables:

- loan-to-value (LTV) ratio;
- annual income;
- credit score; and
- repayment status.

It then selects one of three actions:

1. deny the application;
2. approve at a lower interest rate; or
3. approve at a higher interest rate.

The reward balances simulated interest income against expected default loss.
Borrower finances and property values change stochastically, allowing the agent
to learn under uncertainty.

## Portfolio improvements

The original academic prototype established the MDP and DQN concept. This
portfolio edition makes the experiment easier to inspect and reproduce:

- resets the environment at the start of every episode;
- keeps state names consistent across transitions;
- normalises inputs before they enter the neural network;
- applies credit risk only to approved loans;
- implements a separate target network for stable DQN updates;
- trains on vectorised replay batches;
- separates training from evaluation;
- supports deterministic seeds and command-line configuration;
- saves metrics, model weights and figures instead of opening blocking plots;
- adds automated tests and continuous integration.

These changes mean that results from this edition should not be compared
directly with the figures in the original submission.

## Architecture

```text
Synthetic mortgage environment
        |
        v
Normalised borrower state
        |
        v
Online Q-network -----> epsilon-greedy action
        |                         |
        v                         v
Replay buffer <----------- transition and reward
        |
        v
Target-network update
```

The network contains two fully connected hidden layers with ReLU activations.
The implementation uses experience replay, an epsilon-greedy policy and a
periodically updated target network.

## Repository structure

```text
dynamic-mortgage-pricing-rl/
├── .github/workflows/tests.yml
├── docs/
│   ├── academic-report.pdf
│   └── design.md
├── results/
│   └── README.md
├── src/mortgage_pricing/
│   ├── __init__.py
│   ├── __main__.py
│   ├── agent.py
│   ├── environment.py
│   ├── training.py
│   └── visualisation.py
├── tests/
│   ├── test_agent.py
│   └── test_environment.py
├── .gitattributes
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Mohmdamirian/dynamic-mortgage-pricing-rl.git
cd dynamic-mortgage-pricing-rl

python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the project:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

## Usage

Run the default experiment:

```bash
python -m mortgage_pricing
```

For a shorter smoke run:

```bash
python -m mortgage_pricing --episodes 10 --steps-per-episode 25
```

Useful options:

```text
--episodes             number of training episodes
--steps-per-episode    maximum steps per episode
--evaluation-episodes  number of greedy evaluation episodes
--seed                 reproducibility seed
--output-dir           directory for generated artefacts
```

The run writes:

- `metrics.json` with the configuration and evaluation summary;
- `model.pt` with trained PyTorch weights;
- `training_rewards.png`; and
- `evaluation_actions.png`.

Generated outputs are ignored by Git so that experimental runs do not clutter
the repository.

## Tests

Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions repeats these checks on every push and pull request.

## Academic report and attribution

The [academic report](docs/academic-report.pdf) is included with student
identifiers removed. It documents the submitted group project and its
historical figures. The report was co-authored by **Gopika Raj, Mohammad
Amirian and Mohammadreza Tabatabaei**.

The contribution statement in the report records Mohammad Amirian's work on
the project theme and structure, policy-related code, result visualisation,
analysis of experimental outputs, the conclusion and final review.

The code in this repository is a portfolio-oriented refactor, so some
implementation details differ from the academic report.

## Limitations and responsible use

- All borrower and market behaviour is synthetic.
- The reward and transition equations are deliberately simplified.
- No real mortgage data or protected demographic attributes are used.
- The simulator has not been validated for financial, regulatory or production
  use.
- Fair-lending evaluation, calibration, stress testing and human oversight
  would be essential before any real-world application.
- Reinforcement-learning reward is not equivalent to predictive accuracy or
  evidence of improved commercial performance.

See [docs/design.md](docs/design.md) for the modelling assumptions and known
limitations.

## Licence

See [LICENSE](LICENSE). The academic report remains the joint work of its
named authors and is provided for portfolio review only.

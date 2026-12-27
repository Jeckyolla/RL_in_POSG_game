# Reinforcement Learning in POSG Games

This repository contains several reinforcement learning experiments for games with partial observability and multi-agent interaction.

The main experiments focus on **Love Letter** and **Texas Hold'em**, using Proximal Policy Optimization (PPO) with different environment, observation, and self-play designs.

## Projects

### 1. My Created Love Letter

[`My_created_Love_Letter/`](./My_created_Love_Letter/)

A standalone Python implementation of Love Letter designed for reinforcement learning experiments.

Main features:

- Custom Love Letter environment
- PPO Actor-Critic training
- Legal-action masking
- Shared-policy training
- Best-response training and evaluation
- Support for multi-player experiments
- Monte Carlo search with a belief network that predicts the opponent's hand (2 players)
- Browser game to play against the agent (2 players)

See the project README for implementation, training details, and results.

---

### 2. Poker

[`Poker/`](./Poker/)

A two-player No-Limit Texas Hold'em PPO experiment based on RLCard.

The main objective is to compare two observation designs:

- **Visible observation**: information available at the current decision point
- **Knowledge observation**: visible information plus within-hand action memory and derived betting information

Main features:

- RLCard No-Limit Texas Hold'em environment wrapper
- Card CNN + MLP Actor-Critic architecture
- Legal-action softmax
- Per-player GAE
- PPO training
- Visible-vs-Knowledge policy evaluation

See the project README for the observation definitions, training commands, and evaluation procedure.

---

### 3. Love Letter with PyTAG

[`Love_Letter_PyTAG/`](./Love_Letter_PyTAG/)

A Love Letter reinforcement learning environment and PPO training framework built on PyTAG and TAG.

Main features:

- Support for 2-, 3-, and 4-player Love Letter
- Custom player-view observation design
- Public and known-card memory
- Java/Python state synchronization
- Evaluation against Java Random, OSLA, and MCTS agents
- Checkpoint-pool self-play
- Custom shared-policy / best-response self-play
- Per-player GAE for multi-player shared-policy rollouts

This project depends on **modified versions of PyTAG and TAG / TabletopGames**.

The modified framework code is maintained in separate forks so that the changes can be compared directly against the original upstream projects.

The exact fork branches and tested commits are documented in [`Love_Letter_PyTAG/README.md`](./Love_Letter_PyTAG/README.md).

See the project README for detailed setup and reproducibility instructions.

---

## Repository Structure

```text
RL_in_POSG_game/
├── README.md
├── .gitignore
│
├── My_created_Love_Letter/
│   ├── Letter_env.py
│   ├── Letter_network.py
│   ├── Letter_evaluate.py
│   ├── Letter_pimc.py
│   ├── Letter_belief.py
│   ├── Letter_play.py
│   ├── Letter_play.html
│   ├── cli.py
│   ├── README.md
│   └── requirements.txt
│
├── Poker/
│   ├── Poker_env.py
│   ├── Poker_network.py
│   ├── Poker_evaluate.py
│   ├── README.md
│   └── requirements.txt
│
└── Love_Letter_PyTAG/
    ├── src/
    │   ├── Letter_env_Pytag.py
    │   ├── Letter_network_Pytag.py
    │   ├── Letter_network_Pytag_custom_selfplay.py
    │   └── cli.py
    ├── README.md
    └── requirements.txt
```

Generated model checkpoints and training logs are not included in the repository.

## Installation

Each experiment has its own dependencies and setup instructions.

Enter the desired project directory and follow its `README.md` and `requirements.txt`.

For example:

```bash
cd Poker
pip install -r requirements.txt
```

or:

```bash
cd My_created_Love_Letter
pip install -r requirements.txt
```

The PyTAG Love Letter project additionally requires the modified PyTAG/TAG framework described in its README.

## Notes

These projects were developed primarily for research and experimentation with reinforcement learning in partially observable multi-agent games.

The repository emphasizes reproducible training code rather than distributing pretrained model checkpoints.

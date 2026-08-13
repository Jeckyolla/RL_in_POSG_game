# PPO Texas Hold'em: Visible vs Knowledge Observations

This project implements a two-player No-Limit Texas Hold'em reinforcement learning experiment using **RLCard** and **Proximal Policy Optimization (PPO)**.

The main goal is to compare two observation designs while keeping the policy/value network capacity consistent:

- **visible**: information directly observable at the current decision point.
- **knowledge**: the visible observation plus within-hand action memory and derived betting-context features.

## Project Structure

```text
Poker/
├── Poker_env.py
├── Poker_network.py
├── Poker_evaluate.py
├── README.md
├── requirements.txt
```

### `Poker_env.py`

Contains the RLCard No-Limit Texas Hold'em wrapper and observation construction.

Main components:

- two-player environment wrapper
- legal-action extraction
- 52-card encoding
- betting/stage features
- hand-category and board-texture features
- visible observation
- knowledge observation
- recent action history and action-summary tracking

### `Poker_network.py`

Contains the PPO implementation and model architecture.

Main components:

- card CNN encoder
- MLP feature encoder
- Actor and Critic
- legal-action softmax
- per-player GAE
- PPO rollout collection and update
- checkpoint loading/saving
- training statistics
- model/environment smoke tests

### `Poker_evaluate.py`

Evaluates a trained visible-observation model against a trained knowledge-observation model.

For every evaluation seed, two games are played:

```text
Match A: visible = Player 0, knowledge = Player 1
Match B: knowledge = Player 0, visible = Player 1
```

Swapping seats reduces the effect of player-position bias when comparing the two policies.

---

## Requirements

Recommended:

- Python 3.10+
- NumPy
- PyTorch
- RLCard

Install the dependencies with:

```bash
pip install numpy torch rlcard
```

For a CPU-only machine, use `--device cpu` when training.

---

## Environment

The environment is created from:

```python
rlcard.make("no-limit-holdem")
```

This wrapper is designed for **two-player** No-Limit Texas Hold'em.

The action space contains five actions:

| ID | Action |
|---:|---|
| 0 | Fold |
| 1 | Check / Call |
| 2 | Raise Half Pot |
| 3 | Raise Pot |
| 4 | All-In |

Only currently legal actions are included in the policy distribution.

---

## Observation Modes

### Visible Observation

The visible observation has **129 dimensions**.

```text
Private cards                    52
Visible cards                    52
Stage                             4
Number of public cards            1
Own committed chips / stack       2
Opponent committed chips / stack  2
Hand summary                      2
Board texture                     4
Hand-category flags               9
Best hand category                1
-----------------------------------
Total                           129
```

The observation contains information that is directly visible or can be calculated from the current public game state.

### Knowledge Observation

The knowledge observation has **161 dimensions**.

It contains the complete 129-dimensional visible observation plus 32 additional within-hand memory features:

```text
Visible observation             129
Recent action history            24
Contribution differences          2
Pot dynamics                      2
Action summary                    4
-----------------------------------
Total                           161
```

The recent action history stores the latest three public actions. Each action contains:

```text
Relative actor position   2
Action one-hot            5
Normalized amount         1
---------------------------
Per action                8
```

Therefore:

```text
3 actions × 8 features = 24
```

The knowledge observation does not expose hidden opponent cards. Its additional features are derived from information accumulated during the current hand.

---

## Network Architecture

Both observation modes use the same general Actor-Critic architecture so that the experiment primarily compares observation information rather than model capacity.

### Card Encoder

Each 52-dimensional card block is reshaped into a rank/suit representation and processed by a CNN.

The visible and knowledge observations both contain two card blocks:

- private cards
- visible cards

### Other Features

All non-card features are processed through an MLP.

### Fusion

The card embeddings and non-card embedding are concatenated and passed through a fusion MLP.

The resulting representation is used by:

```text
Actor  -> 5 action logits
Critic -> scalar state value
```

---

## PPO Training

The implementation uses:

- clipped PPO policy objective
- clipped value objective
- entropy regularization
- gradient clipping
- legal-action probability distributions
- per-player GAE

Poker transitions from Player 0 and Player 1 are interleaved in the rollout buffer. Player IDs are therefore stored with each transition, and GAE is computed separately for each player's chronological trajectory.

Intermediate rewards are zero. At the end of an episode, the RLCard payoff is scaled and assigned to each player's final transition:

```text
scaled reward = payoff × 0.01
```

---

## Smoke Tests

Run the model-only smoke test:

```bash
python Poker_network.py --model-smoke
```

Run an environment smoke test with visible observations:

```bash
python Poker_network.py --env-smoke --obs-mode visible
```

Run an environment smoke test with knowledge observations:

```bash
python Poker_network.py --env-smoke --obs-mode knowledge
```

---

## Training

### Train the Visible Model

```bash
python Poker_network.py \
  --obs-mode visible \
  --updates 1000 \
  --device cuda
```

### Train the Knowledge Model

```bash
python Poker_network.py \
  --obs-mode knowledge \
  --updates 1000 \
  --device cuda
```

For CPU training:

```bash
python Poker_network.py \
  --obs-mode visible \
  --updates 1000 \
  --device cpu
```

### Custom Training Parameters

```bash
python Poker_network.py \
  --obs-mode knowledge \
  --seed 42 \
  --steps 2048 \
  --updates 1000 \
  --epochs 2 \
  --minibatch 512 \
  --log-every 100 \
  --save-every 1000 \
  --out-dir ./poker_models \
  --device cuda
```

Important command-line arguments:

| Argument | Default | Description |
|---|---:|---|
| `--obs-mode` | `visible` | `visible` or `knowledge` |
| `--seed` | `42` | Environment seed |
| `--device` | `cuda` | PyTorch device |
| `--steps` | `2048` | Target rollout steps per PPO update |
| `--updates` | `0` | Number of PPO updates |
| `--epochs` | `2` | PPO epochs per update |
| `--minibatch` | `512` | PPO minibatch size |
| `--log-every` | `100` | Console logging interval |
| `--save-every` | `1000` | Checkpoint interval |
| `--target-name` | automatic | Checkpoint/statistics prefix |
| `--out-dir` | `./poker_models` | Output directory |
| `--load` | `None` | Checkpoint to load |
| `--start-update` | `0` | Starting update number |

If `--target-name` is not provided, the default names are:

```text
poker_visible
poker_knowledge
```

---

## Continue Training from a Checkpoint

Use `--load` to restore the Actor, Critic, and optimizer states.

Example:

```bash
python Poker_network.py \
  --obs-mode visible \
  --load ./poker_models/poker_visible_seed42_updates1000.pt \
  --start-update 1000 \
  --updates 500 \
  --device cuda
```

This continues training and numbers the new updates from 1001 onward.

---

## Output Files

By default, training outputs are stored in:

```text
./poker_models/
```

Checkpoint example:

```text
poker_visible_seed42_updates1000.pt
```

Training statistics example:

```text
poker_visible_training_stats.json
```

The saved checkpoint contains:

- Actor parameters
- Critic parameters
- Actor optimizer state
- Critic optimizer state
- PPO configuration
- observation mode
- observation dimension
- action dimension

The JSON training log records values such as:

- policy loss
- value loss
- entropy
- approximate KL divergence
- clip fraction
- number of episodes
- average episode length
- average payoff by player
- win rate by player
- action-selection rates
- all-in rate when all-in is legal

---

## Visible vs Knowledge Evaluation

After training both models, compare them with:

```bash
python Poker_evaluate.py \
  --visible-ckpt ./poker_models/poker_visible_seed42_updates1000.pt \
  --knowledge-ckpt ./poker_models/poker_knowledge_seed42_updates1000.pt \
  --matches 1000 \
  --device cuda
```

On a CPU:

```bash
python Poker_evaluate.py \
  --visible-ckpt ./poker_models/poker_visible_seed42_updates1000.pt \
  --knowledge-ckpt ./poker_models/poker_knowledge_seed42_updates1000.pt \
  --matches 1000 \
  --device cpu
```

The evaluation uses both seat assignments for every seed, so:

```text
--matches 1000
```

produces:

```text
2000 total games
```

### Evaluation Metrics

Important outputs include:

- `visible_avg_payoff`
- `knowledge_avg_payoff`
- `knowledge_minus_visible`
- payoff separated by Player 0 / Player 1 seat
- visible win rate
- knowledge win rate
- action-selection rates
- all-in-given-legal rate
- average policy entropy
- average maximum legal-action probability

The reported win rates are calculated from the proportion of evaluated payoffs greater than zero.

### Deterministic Evaluation

By default, actions are sampled from the policy distribution.

For greedy legal-action selection:

```bash
python Poker_evaluate.py \
  --visible-ckpt <visible_checkpoint> \
  --knowledge-ckpt <knowledge_checkpoint> \
  --matches 1000 \
  --deterministic
```

---

## Legacy Names

Older versions of the project used:

```text
flat       -> visible
structured -> knowledge
```

The environment keeps these aliases for compatibility.

`Poker_evaluate.py` also accepts the old checkpoint arguments:

```text
--flat-ckpt
--structured-ckpt
```

New code and documentation use `visible` and `knowledge`.

---

## Reproducibility

Training and evaluation support fixed seeds.

Example:

```bash
python Poker_network.py \
  --obs-mode visible \
  --seed 42 \
  --updates 1000
```

Evaluation generates deterministic environment seeds from the supplied base seed and evaluates both seat assignments using the same seed for each paired comparison.

GPU training can still show small numerical differences across hardware, CUDA, and PyTorch versions.

---

## Notes

- The current environment wrapper supports two-player games only.
- The project compares observation designs rather than different network capacities.
- Knowledge observations use only information accumulated or derived from the current hand; they do not reveal the opponent's hidden cards.
- Legal-action filtering is applied both during rollout collection and PPO probability recomputation.

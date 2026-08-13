# Love Letter PPO with PyTAG

This project contains PPO-based reinforcement learning experiments for **Love Letter** using modified versions of **PyTAG** and **TAG / TabletopGames**.

The project supports 2-, 3-, and 4-player games and includes two training approaches:

1. **Checkpoint-pool self-play** (`Letter_network_Pytag.py`)
2. **Custom shared-policy / best-response self-play** (`Letter_network_Pytag_custom_selfplay.py`)

The environment wrapper (`Letter_env_Pytag.py`) extends PyTAG/TAG with a custom player-view observation, known-card memory, Java-side action decoding, and Java action-trace synchronization.

---

## Modified PyTAG and TAG Are Required

This project does **not** target the unmodified upstream versions of PyTAG and TAG.

Two modified forks are required for reproducibility.

### PyTAG

Repository:

https://github.com/Jeckyolla/PyTAG

Required branch:

```text
love-letter-modifications-latest
```

Tested commit:

```text
3c124befee375724c0f028218206512e5358964a
```

This fork is based on the latest upstream PyTAG and contains a small modification that keeps the JPype JVM running when a PyTAG environment is closed.

JPype does not reliably support restarting the JVM within the same Python process. Keeping the JVM alive allows multiple PyTAG environments to be created and used during training and evaluation.

### TAG / TabletopGames

Repository:

https://github.com/Jeckyolla/TabletopGames

Required branch:

```text
love-letter-modifications-latest
```

Tested commit:

```text
9be795d85e9b5861e4e51cc40e712812f10038cf
```

This fork adds Java-side action tracing for PyTAG.

The main additions include:

```text
clearActionTrace()
getAndClearActionTraceJSON()
```

and:

```text
ActionTraceListener
```

The listener records actions performed by both Python-controlled and Java-controlled players so that the Python Love Letter environment can synchronize information revealed during Java baseline play.

Do not replace these forks with the unmodified upstream repositories unless the same modifications are applied.

---

## Installation

A recommended directory layout is:

```text
RL/
├── RL_in_POSG_game/
├── PyTAG/
└── TabletopGames/
```

### 1. Clone the main repository

```bash
git clone https://github.com/Jeckyolla/RL_in_POSG_game.git
cd RL_in_POSG_game
```

### 2. Clone the modified PyTAG fork

From the parent directory:

```bash
git clone -b love-letter-modifications-latest \
  https://github.com/Jeckyolla/PyTAG.git
```

For exact reproducibility:

```bash
cd PyTAG
git checkout 3c124befee375724c0f028218206512e5358964a
```

Install PyTAG into the Python environment:

```bash
pip install -e .
```

### 3. Clone the modified TabletopGames fork

```bash
cd ..
git clone -b love-letter-modifications-latest \
  https://github.com/Jeckyolla/TabletopGames.git
```

For exact reproducibility:

```bash
cd TabletopGames
git checkout 9be795d85e9b5861e4e51cc40e712812f10038cf
```

### 4. Build TAG

Build the modified TAG source using Maven:

```bash
mvn -DskipTests package
```

The PyTAG-compatible JAR should be generated under:

```text
TabletopGames/target/TAG-pytag.jar
```

### 5. Configure PyTAG to use the modified TAG build

Set `PYTAG_JAR_PATH` to the generated JAR:

```bash
export PYTAG_JAR_PATH=/absolute/path/to/TabletopGames/target/TAG-pytag.jar
```

For example:

```bash
export PYTAG_JAR_PATH=$HOME/Desktop/RL/TabletopGames/target/TAG-pytag.jar
```

This environment variable must be available in the shell used to start the training scripts.

---

## Project Structure

```text
Love_Letter_PyTAG/
├── README.md
├── requirements.txt
└── src/
    ├── Letter_env_Pytag.py
    ├── Letter_network_Pytag.py
    ├── Letter_network_Pytag_custom_selfplay.py
    └── cli.py
```

Training automatically creates model and log directories such as:

```text
pytag_2p_models/
pytag_3p_models/
pytag_4p_models/

pytag_custom_2p_models/
pytag_custom_3p_models/
pytag_custom_4p_models/
```

These generated directories do not need to be committed to Git.

---

## Main Files

### `Letter_env_Pytag.py`

Provides the `PyTAGLetterEnv` wrapper around `MultiAgentPyTAG`.

Main responsibilities include:

- supporting 2-, 3-, and 4-player Love Letter;
- exposing legal PyTAG action indices;
- decoding Java-side Love Letter actions;
- synchronizing scores, hands, discards, protection, survival state, and remaining cards;
- maintaining player-view known-card information;
- constructing the custom observation;
- supporting mixed Python/Java-agent evaluation;
- reading Java-side action traces produced by the modified TAG implementation.

The environment treats the Java TAG state and action tree as the source of truth for game execution.

---

### `Letter_network_Pytag.py`

Implements PPO training with **checkpoint-pool self-play**.

The learner:

- trains from a randomly selected seat;
- plays against frozen historical policy snapshots;
- periodically updates the opponent pool;
- saves checkpoints during training;
- periodically evaluates against Java baseline agents.

Supported Java baselines include:

```text
Random
OSLA
MCTS
```

Only transitions belonging to the learner seat are stored in each match.

Because the stored trajectory belongs to one learner seat, standard chronological Generalized Advantage Estimation (GAE) is used.

---

### `Letter_network_Pytag_custom_selfplay.py`

Implements custom **shared-policy / best-response self-play**.

The overall procedure is:

```text
shared-policy warm-up
        ↓
train a fresh best response for each seat
        ↓
evaluate the best-response gap
        ↓
extend best-response training when required
        ↓
train the shared policy against a mixture of
shared-policy and best-response opponents
        ↓
repeat
```

Shared-policy rollouts contain transitions generated by multiple players.

Player IDs are therefore stored in the rollout buffer, and GAE is computed separately for each player's chronological trajectory.

Best-response rollouts contain transitions from only one trainable seat and use standard chronological GAE.

---

## Observation Space

The observation dimension is:

```text
27 + 21 × number_of_players
```

Therefore:

```text
2 players: 69
3 players: 90
4 players: 111
```

The observation contains player-view information including:

- remaining draw-pile ratio;
- current hand information;
- remaining-card distribution from the acting player's perspective;
- current score relative to the match-winning threshold;
- score difference relative to the strongest opponent;
- known opponent-card information;
- information about whether another player knows the acting player's card;
- survival state;
- Handmaid protection state;
- previously played cards;
- visible reserve-card information in the 2-player game.

The remaining-card distribution is constructed from the acting player's information state rather than from the complete hidden game state.

Publicly known cards, the acting player's own cards, and opponent cards known to the acting player are handled accordingly.

---

## Action Space

PyTAG uses the Java-side Love Letter action tree to determine currently available actions.

Love Letter actions include combinations involving:

- Guard and announced card;
- Priest target;
- Baron target;
- Handmaid;
- Prince target;
- King target;
- Countess;
- Princess.

The Python environment keeps the original PyTAG action indices.

PPO probabilities are computed only over currently legal action indices using an action mask.

---

## Java Action Trace

Java baseline agents can perform several actions between two Python decisions.

To preserve the information revealed by these actions, the modified TAG fork records action events through `ActionTraceListener`.

The execution flow is approximately:

```text
Python selects action
        ↓
ACTION_CHOSEN
        ↓
TAG executes action
        ↓
ACTION_TAKEN
        ↓
Java opponent may act
        ↓
ACTION_CHOSEN
        ↓
TAG executes action
        ↓
ACTION_TAKEN
        ↓
control returns to Python
```

Before a Python step, the Python environment clears the previous trace.

After the Java step completes, the environment reads:

```text
getAndClearActionTraceJSON()
```

The trace can contain information such as:

- acting player;
- target player;
- played card;
- announced Guard card;
- action class;
- action representation;
- round before and after the action;
- current player after the action;
- selected state information before and after the action.

This is primarily used to keep the Python-side player-view information synchronized when Java agents such as Random, OSLA, or MCTS are used.

---

## PPO Architecture

Both training scripts use an Actor-Critic PPO implementation with two-layer MLPs.

Default architecture:

```text
Actor:
observation
    ↓
256
    ↓
ReLU
    ↓
256
    ↓
ReLU
    ↓
action logits
```

```text
Critic:
observation
    ↓
256
    ↓
ReLU
    ↓
256
    ↓
ReLU
    ↓
scalar value
```

The PPO implementation includes:

- legal-action masking;
- clipped policy objective;
- clipped value objective;
- entropy regularization;
- gradient clipping;
- Generalized Advantage Estimation (GAE).

---

## Reward

### Checkpoint-Pool Training

The checkpoint-pool implementation primarily uses match-level rewards:

```text
match win  = +1
match loss = -1
```

### Custom Self-Play

The custom self-play implementation additionally supports round-level shaping:

```text
round win  = +0.05
match win  = +1
match loss = -1
```

---

## Command-Line Arguments

The shared `cli.py` provides common training arguments.

| Argument | Default | Description |
|---|---:|---|
| `--seed` | `None` | Random seed |
| `--n_players` | `2` | Number of players: 2, 3, or 4 |
| `--device` | auto | `cuda`, `cpu`, or automatic selection |
| `--steps` | `4000` | Learner steps collected per PPO update |
| `--epochs` | `4` | PPO epochs |
| `--minibatch` | `500` | PPO minibatch size |
| `--log_every` | `10` | Logging interval |
| `--gap` | `0.1` | BR `gap_win` threshold |
| `--save` | empty | Optional additional final checkpoint path |

---

## Training: Checkpoint-Pool Self-Play

Run from `Love_Letter_PyTAG`:

```bash
python src/Letter_network_Pytag.py --n_players 2
```

Example:

```bash
python src/Letter_network_Pytag.py \
  --n_players 3 \
  --seed 42 \
  --device cuda \
  --steps 4000 \
  --epochs 4 \
  --minibatch 500
```

The output directory is selected automatically according to the number of players.

For example:

```text
pytag_3p_models/
```

During training, the script periodically:

- stores policy checkpoints;
- adds historical policies to the opponent pool;
- evaluates against Java Random / OSLA / MCTS agents;
- saves training statistics and evaluation results.

---

## Training: Custom Self-Play

Run:

```bash
python src/Letter_network_Pytag_custom_selfplay.py --n_players 2
```

Example:

```bash
python src/Letter_network_Pytag_custom_selfplay.py \
  --n_players 2 \
  --gap 0.05 \
  --seed 42 \
  --device cuda
```

The output directory is automatically selected.

For example:

```text
pytag_custom_2p_models/
```

---

## Best-Response Gap

For a selected best-response seat:

```text
U_win_base
```

is the seat's win rate when every player uses the shared policy.

```text
U_win_br
```

is the same seat's win rate when that seat uses the trained best response while all other seats continue using the shared policy.

The primary exploitability-style training metric is:

```text
gap_win = U_win_br - U_win_base
```

The training code can also report:

```text
gap_train = U_train_br - U_train_base
```

where `U_train` includes the shaped rewards used during training.

The `--gap` argument controls the best-response extension threshold.

For example:

```text
--gap 0.05
```

causes BR training to continue while:

```text
gap_win <= 0.05
```

until the target is exceeded or the configured maximum number of BR extensions is reached.

---

## Evaluation Against Java Baselines

Both training approaches support evaluation against Java-side PyTAG agents:

```text
random
osla
mcts
```

The Python learner is rotated across player positions during evaluation.

Evaluation statistics include:

- learner win rate;
- per-seat win rate;
- winner histogram;
- learner score;
- score difference from the strongest player.

Java baseline evaluation depends on the modified TAG action-trace support described above.

---

## Reproducibility

Use a fixed seed:

```bash
python src/Letter_network_Pytag.py \
  --n_players 2 \
  --seed 42
```

The training code applies the seed to components including:

- the PyTAG environment;
- Python `random`;
- NumPy;
- PyTorch;
- CUDA random-number generators when CUDA is available.

Exact numerical results may still vary between hardware, CUDA versions, JVM versions, and PyTorch configurations.

For dependency reproducibility, the tested versions are:

```text
PyTAG
branch: love-letter-modifications-latest
commit: 3c124befee375724c0f028218206512e5358964a
```

```text
TabletopGames
branch: love-letter-modifications-latest
commit: 9be795d85e9b5861e4e51cc40e712812f10038cf
```

---

## Output Files

Typical checkpoint-pool output:

```text
pytag_2p_models/
├── pytag_ppo_seed42_checkpoint100000.pt
├── pytag_ppo_training_stats_42.json
└── pytag_ppo_java_baseline_eval_42.json
```

Typical custom self-play output:

```text
pytag_custom_2p_models/
├── pytag_custom_seed42_shared_step100000.pt
├── pytag_custom_seed42_br_seat0_shared100000.pt
├── pytag_custom_seed42_br_seat1_shared100000.pt
├── pytag_custom_training_stats_42.json
├── pytag_custom_java_baseline_eval_42.json
└── pytag_custom_seed42_final.pt
```

Generated checkpoints, logs, and model directories should normally remain outside version control.

---

## Requirements

The Python project directly depends on:

- Python
- NumPy
- PyTorch
- JPype
- modified PyTAG
- modified TAG / TabletopGames

Install the Python dependencies listed in:

```text
requirements.txt
```

The Java environment additionally requires Maven and a compatible Java installation for building TabletopGames.

Because PyTAG and TAG are source-level modified dependencies, their Git commits should be treated as part of the experiment configuration.

---

## Upstream Projects

This work builds on the following projects:

PyTAG:

https://github.com/martinballa/PyTAG

TabletopGames / TAG:

https://github.com/GAIGResearch/TabletopGames

The modified forks retain their original project history, licenses, and attribution.

---

## License

This repository contains research code developed on top of PyTAG and TAG / TabletopGames.

Refer to the individual dependency repositories for their respective licenses and attribution requirements.

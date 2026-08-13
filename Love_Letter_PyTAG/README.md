# Love Letter PPO with PyTAG

This project contains PPO-based reinforcement learning experiments for **Love Letter** using a modified version of **PyTAG** and **TAG**.

The project supports 2-, 3-, and 4-player games and includes two training approaches:

1. **Checkpoint-pool self-play** (`Letter_network_Pytag.py`)
2. **Custom shared / best-response self-play** (`Letter_network_Pytag_custom_selfplay.py`)

The environment wrapper (`Letter_env_Pytag.py`) extends PyTAG/TAG with a custom player-view observation, public/known-card memory, Java-side action decoding, and Java action-trace synchronization.

## Important: Modified PyTAG and TAG Are Required

This project does **not** target the unmodified upstream versions of PyTAG and TAG.

The Love Letter wrapper and Java-baseline evaluation depend on modified PyTAG/TAG functionality, including Java-side state access and action-trace APIs such as:

```text
clearActionTrace()
getAndClearActionTraceJSON()
```

For reproducibility, use the modified PyTAG and TAG versions distributed with this project (or the exact fork/commit referenced by this repository).

Do not replace them with the upstream versions unless the same modifications are applied.

## Recommended Project Structure

```text
Love_Letter_PyTAG/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── Letter_env_Pytag.py
│   ├── Letter_network_Pytag.py
│   ├── Letter_network_Pytag_custom_selfplay.py
│   └── cli.py
└── third_party/
    ├── PyTAG/
    └── TabletopGames/
```

Model folders are generated automatically during training and do not need to be included in the repository.

Depending on the selected training script and number of players, output folders are created as:

```text
pytag_2p_models/
pytag_3p_models/
pytag_4p_models/

pytag_custom_2p_models/
pytag_custom_3p_models/
pytag_custom_4p_models/
```

These folders contain checkpoints and JSON training/evaluation logs.

## Main Files

### `Letter_env_Pytag.py`

Provides the `PyTAGLetterEnv` wrapper around `MultiAgentPyTAG`.

Main responsibilities include:

- supporting 2-, 3-, and 4-player Love Letter;
- exposing the current legal PyTAG action indices;
- decoding Java-side Love Letter actions;
- synchronizing score, hands, discards, protection, survival state, and remaining cards;
- maintaining player-view known-card information;
- constructing the custom observation;
- supporting mixed Python/Java-agent evaluation;
- reading Java-side action traces for baseline-agent matches.

### `Letter_network_Pytag.py`

Implements PPO training with a checkpoint-pool self-play strategy.

The learner:

- trains from a randomly selected seat for each match;
- plays against frozen historical policy snapshots;
- periodically refreshes opponent policies;
- stores checkpoints during training;
- periodically evaluates against PyTAG Java baseline agents:
  - Random
  - OSLA
  - MCTS

Only the learner-seat transitions are stored in each match, so standard chronological GAE is used.

### `Letter_network_Pytag_custom_selfplay.py`

Implements the custom self-play procedure used for shared-policy / best-response training.

The main flow is:

```text
shared-policy warm-up
        ↓
build a fresh BR for each seat
        ↓
evaluate BR gap
        ↓
extend BR training when the gap is below the configured threshold
        ↓
train the shared policy against a mixture of
all-shared games and BR-seat games
        ↓
repeat
```

Shared-policy rollouts contain interleaved transitions from multiple players. Player IDs are therefore stored in the rollout buffer and GAE is computed separately for each player's chronological trajectory.

Best-response rollouts contain transitions from only one trainable seat and use standard flat GAE.

## Observation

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

The observation contains player-view information such as:

- remaining draw-pile ratio;
- current two-card hand distribution;
- remaining-card distribution from the acting player's perspective;
- current score relative to the match-winning threshold;
- score difference relative to the strongest opponent;
- known opponent-card information;
- whether other players know the acting player's card;
- survival state;
- Handmaid protection state;
- previously played card information;
- visible reserve-card information in the 2-player game.

The player-view remaining-card distribution removes publicly known cards, the acting player's own hand, and opponent cards already known to that player.

## Action Space

The PyTAG Love Letter action space contains action combinations for:

- Guard and announced card;
- Priest target;
- Baron target;
- Handmaid;
- Prince target;
- King target;
- Countess;
- Princess.

The environment uses the Java-side action tree as the source of truth when decoding the selected action.

PPO probabilities are computed only over currently legal action indices.

## PPO

Both training scripts use Actor-Critic PPO with two-layer MLPs.

Default hidden architecture:

```text
Actor:
observation → 256 → ReLU → 256 → ReLU → action logits

Critic:
observation → 256 → ReLU → 256 → ReLU → scalar value
```

The PPO implementation includes:

- legal-action softmax;
- clipped policy objective;
- clipped value objective;
- entropy regularization;
- gradient clipping;
- Generalized Advantage Estimation (GAE).

## Reward

The checkpoint-pool training script uses match-level reward:

```text
match win  = +1
match loss = -1
```

The custom self-play script additionally supports a round-win reward:

```text
round win  = +0.05
match win  = +1
match loss = -1
```

## Command-Line Arguments

The shared `cli.py` provides the common training arguments.

Common options:

| Argument | Default | Description |
|---|---:|---|
| `--seed` | `None` | Random seed |
| `--n_players` | `2` | Number of players: 2, 3, or 4 |
| `--device` | auto | `cuda`, `cpu`, or automatic selection |
| `--steps` | `4000` | Learner steps collected per PPO update |
| `--epochs` | `4` | PPO epochs |
| `--minibatch` | `500` | PPO minibatch size |
| `--log_every` | `10` | Logging interval for checkpoint-pool training |
| `--gap` | `0.1` | BR `gap_win` threshold used by custom self-play |
| `--save` | empty | Optional additional final-checkpoint path |

## Training: Checkpoint-Pool Self-Play

From the project root:

```bash
python src/Letter_network_Pytag.py --n_players 2
```

Example with explicit parameters:

```bash
python src/Letter_network_Pytag.py \
  --n_players 3 \
  --seed 42 \
  --device cuda \
  --steps 4000 \
  --epochs 4 \
  --minibatch 500
```

The output directory is selected automatically from the player count:

```text
pytag_3p_models/
```

The trainer periodically:

- evaluates against Random / OSLA / MCTS Java policies;
- adds frozen learner snapshots to the opponent pool;
- saves checkpoints and JSON logs.

## Training: Custom Self-Play

Run:

```bash
python src/Letter_network_Pytag_custom_selfplay.py --n_players 2
```

Example with a custom BR gap threshold:

```bash
python src/Letter_network_Pytag_custom_selfplay.py \
  --n_players 2 \
  --gap 0.05 \
  --seed 42 \
  --device cuda
```

`--gap` controls the minimum BR `gap_win` target.

For example:

```text
--gap 0.05
```

means that BR training continues while:

```text
gap_win <= 0.05
```

until the threshold is exceeded or the maximum number of BR extensions is reached.

The output directory is created automatically:

```text
pytag_custom_2p_models/
```

## Gap Evaluation

For a selected BR seat:

```text
U_win_base
```

is the seat's win rate when all seats use the shared policy.

```text
U_win_br
```

is the same seat's win rate when that seat uses the trained BR while all other seats continue using the shared policy.

The primary gap metric is:

```text
gap_win = U_win_br - U_win_base
```

The custom self-play procedure also reports:

```text
gap_train = U_train_br - U_train_base
```

where `U_train` includes the configured shaped training rewards.

## Evaluation Against Java Baselines

Both training approaches can evaluate the Python PPO policy against Java-side PyTAG agents:

```text
random
osla
mcts
```

The Python learner seat is rotated across player positions during evaluation.

Evaluation logs include:

- learner win rate;
- per-seat win rate;
- winner histogram;
- learner score;
- score difference from the strongest player.

This feature depends on the modified Java-side action-trace support in TAG/PyTAG.

## Reproducibility

Use a fixed seed:

```bash
python src/Letter_network_Pytag.py \
  --n_players 2 \
  --seed 42
```

The seed is applied to:

- the PyTAG environment;
- Python `random`;
- NumPy;
- PyTorch;
- CUDA random-number generators when CUDA is available.

Exact GPU results can still vary across hardware, CUDA, JVM, and PyTorch configurations.

## Output Files

Training automatically creates model/log directories.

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

Generated checkpoints and training logs do not need to be committed to Git.

## Notes on the Modified Dependencies

For a reproducible release, the modified PyTAG and TAG versions should be pinned to exact commits.

A recommended setup is:

```text
third_party/PyTAG/         -> modified PyTAG fork
third_party/TabletopGames/ -> modified TAG fork
```

If Git submodules are used, clone the repository with:

```bash
git clone --recurse-submodules <repository-url>
```

For an existing clone:

```bash
git submodule update --init --recursive
```

Keep the original upstream license and attribution files in both modified dependency repositories.

## Requirements

This project directly uses:

- NumPy
- PyTorch
- modified PyTAG
- modified TAG / TabletopGames
- the Python/Java dependencies required by the modified PyTAG installation

Because PyTAG/TAG are modified dependencies, pinning their Git commits is more important than relying on an upstream package version alone.

Use the exact environment versions used for your experiments when preparing `requirements.txt`.

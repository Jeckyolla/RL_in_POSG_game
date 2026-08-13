# PPO-Based Love Letter Training

This repository contains a pure-Python implementation of **Love Letter** and a multi-agent reinforcement learning pipeline based on **Proximal Policy Optimization (PPO)**.

The project supports:

- 2-, 3-, and 4-player Love Letter matches
- shared-policy self-play
- seat-specific best-response (BR) training
- shared-policy training against a BR pool
- legal-action softmax
- per-player GAE for interleaved multi-agent trajectories
- checkpoint saving, training statistics, and gap evaluation

## Project Structure

```text
My_created_Love_Letter/
├── Letter_env.py       # Love Letter environment and observation/action logic
├── Letter_network.py   # PPO models, rollout collection, training, and evaluation
└── cli.py              # Command-line arguments
```

## Requirements

- Python 3.10 or later
- PyTorch
- NumPy

Install the required packages with:

```bash
pip install torch numpy
```

## Training Workflow

The intended workflow alternates between shared-policy training and best-response training.

From the repository root, run:

```bash
python Upload/My_created_Love_Letter/Letter_network.py --n_players 2 --shared_training
```

Then run:

```bash
python Upload/My_created_Love_Letter/Letter_network.py --n_players 2 --br_training
```

Repeat these two commands alternately:

```text
shared-policy training
        ↓
best-response training
        ↓
shared-policy training
        ↓
best-response training
        ↓
...
```

After every stage, inspect the printed evaluation results and saved training statistics before deciding whether to keep the newly generated checkpoints.

### First Run

The script automatically searches for the latest shared-policy and BR checkpoints.

When no matching checkpoints are found, it first creates:

- one shared policy
- one BR policy for each player seat

The initial shared policy is trained through self-play. Each initial BR is trained against the current shared policy.

### Shared-Policy Training

The following command starts shared-policy training against the current BR pool:

```bash
python Upload/My_created_Love_Letter/Letter_network.py \
  --n_players 2 \
  --shared_training
```

This stage:

1. loads the latest shared-policy checkpoint;
2. loads the latest BR checkpoint for each seat;
3. creates a new randomly initialized shared policy;
4. trains it against the BR pool;
5. compares the new shared policy with the previous shared policy.

For each match, one seat is controlled by a BR policy and the remaining seats use the shared policy. Only shared-policy transitions are stored for PPO training.

### Best-Response Training

The following command trains new BR policies against the current shared policy:

```bash
python Upload/My_created_Love_Letter/Letter_network.py \
  --n_players 2 \
  --br_training
```

This stage:

1. loads the latest shared policy;
2. creates a new randomly initialized BR for each seat;
3. trains each BR against the shared policy;
4. evaluates the resulting BR gap.

A new BR is intentionally initialized from random parameters rather than continued from the previous BR checkpoint.

## Model Selection

Checkpoints are stored in a folder based on the player count:

```text
2_player_models/
3_player_models/
4_player_models/
```

The folder is created relative to the current working directory.

Typical checkpoint names are:

```text
shared_2p_seed42_updates250.pt
br_seat0_seed42_updates250.pt
br_seat1_seed42_updates250.pt
```

The loader selects the matching checkpoint with the largest `_updates<number>` value.

Therefore, when a newly trained model performs worse and should not be retained, archive, rename, or remove its higher-update checkpoint before starting the next iteration. Otherwise, it will be treated as the latest model on the next run.

Training statistics are appended to JSON files such as:

```text
shared_2p_training_stats.json
br_seat0_training_stats.json
br_seat1_training_stats.json
```

## Gap Evaluation

The main evaluation metric is:

```text
gap_win = U_win_br - U_win_base
```

where:

- `U_win_base` is the evaluated seat's win rate when all seats use the shared policy;
- `U_win_br` is the same seat's win rate when that seat uses its BR policy;
- `gap_win > 0` means that the BR outperforms the shared-policy baseline;
- a smaller positive gap indicates that the shared policy is less exploitable by the evaluated BR.

The shaped-return metric is:

```text
gap_train = U_train_br - U_train_base
```

The training return includes:

- round win: `+0.05`
- match win: `+1.0`
- match loss: `-1.0`

During shared-policy comparison, the program computes the largest positive increase in `gap_win` across the BR seats:

```text
max_gap_increase =
    max(0, gap_new(seat) - gap_old(seat))
```

If the maximum increase is greater than `0.04`, the program performs additional shared-policy training, up to the configured retry limit.

During BR training, a negative `gap_win` may trigger additional BR updates because the newly trained BR has not yet exceeded the shared-policy baseline at that seat.

## PPO Implementation

### Actor and Critic

Both networks use multilayer perceptrons with two hidden layers:

```text
input → 256 → ReLU → 256 → ReLU → output
```

The actor produces logits over the complete action space. The critic estimates a scalar state value.

### Legal-Action Softmax

The policy distribution is constructed only from currently legal actions.

The rollout buffer stores:

- selected action
- old log probability
- legal-action list

During the PPO update, the legal-action distribution is reconstructed so that the probability ratio is computed over the same legal action set.

### Multi-Player GAE

Transitions generated by multiple players are interleaved in the rollout buffer.

The buffer therefore records each transition's player ID, and GAE is computed separately for each player's chronological trajectory before the PPO minibatch update.

Single-seat BR rollouts contain transitions from only one trainable player and use the standard flat GAE calculation.

### Observation Design

The actor and critic both use player-view observations.

The observation includes information such as:

- the acting player's hand
- remaining-card ratio
- public card memory
- privately known opponent cards
- token progress
- survival and protection status
- previously played cards

A centralized critic with privileged hidden information is not used in the reported training design.

## Command-Line Arguments

Common arguments include:

| Argument | Default | Description |
|---|---:|---|
| `--seed` | `None` | Environment and training seed |
| `--n_players` | `2` | Number of players: 2, 3, or 4 |
| `--device` | `cuda` | PyTorch device, such as `cuda` or `cpu` |
| `--updates` | `250` | Shared-policy PPO updates |
| `--br_updates` | `250` | BR PPO updates |
| `--steps` | `4000` | Target rollout steps per update |
| `--epochs` | `4` | PPO epochs per update |
| `--minibatch` | `500` | PPO minibatch size |
| `--log_every` | `10` | Console logging interval |
| `--save_every` | `50` | Checkpoint-saving interval |
| `--shared_training` | disabled | Train a new shared policy against the BR pool |
| `--br_training` | disabled | Train new randomly initialized BR policies |

Example using the CPU:

```bash
python Upload/My_created_Love_Letter/Letter_network.py \
  --n_players 2 \
  --device cpu \
  --shared_training
```

Example with custom training parameters:

```bash
python Upload/My_created_Love_Letter/Letter_network.py \
  --n_players 3 \
  --device cuda \
  --updates 300 \
  --br_updates 200 \
  --steps 8000 \
  --epochs 4 \
  --minibatch 500 \
  --shared_training
```

## Reproducibility

Set a fixed seed to make environment sampling and model initialization more reproducible:

```bash
python Upload/My_created_Love_Letter/Letter_network.py \
  --n_players 2 \
  --seed 42 \
  --shared_training
```

The seed is applied to:

- the Love Letter environment
- NumPy
- PyTorch
- CUDA random-number generators when CUDA is available

Exact GPU results may still vary across hardware and software configurations.

## Recommended Iteration Procedure

1. Run shared-policy training.
2. Review `gap_win`, `gap_train`, training loss, and saved JSON statistics.
3. Keep or reject the new shared checkpoint.
4. Run BR training.
5. Review each seat's BR gap.
6. Keep or reject the new BR checkpoints.
7. Repeat the process until the performance is satisfactory.

This is research-oriented code. Model selection is intentionally performed manually rather than automatically accepting every newly generated checkpoint.

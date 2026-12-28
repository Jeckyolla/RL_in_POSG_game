# Technical Documentation

How the agent is trained, evaluated and improved by search. For an overview and the results see [README.md](README.md).

Run all commands from the `My_created_Love_Letter/` folder, because checkpoints are looked up relative to the current directory.

## Contents

- [Project Structure](#project-structure)
- [Training Workflow](#training-workflow)
- [Model Selection](#model-selection)
- [Gap Evaluation](#gap-evaluation)
- [Evaluation Against Fixed Players](#evaluation-against-fixed-players)
- [Monte Carlo Search](#monte-carlo-search)
- [PPO Implementation](#ppo-implementation)
- [Command-Line Arguments](#command-line-arguments)
- [Reproducibility](#reproducibility)
- [Recommended Iteration Procedure](#recommended-iteration-procedure)

## Project Structure

```text
My_created_Love_Letter/
├── Letter_env.py       # Love Letter environment and observation/action logic
├── Letter_network.py   # PPO models, rollout collection, training, and gap evaluation
├── cli.py              # Command-line arguments of the training
├── Letter_evaluate.py  # Evaluate a policy against random and rule-based players
├── Letter_pimc.py      # Monte Carlo search and its evaluation
├── Letter_belief.py    # Train the network that predicts the opponent's hand
├── Letter_play.py      # Local web server to play against the agent
├── Letter_play.html    # Page of the browser game
└── images/             # Charts of the README
```

## Training Workflow

The full workflow alternates between shared-policy training and best-response training. The results in the README come from self-play only, without best responses:

```bash
python Letter_network.py --n_players 2 --seed 42 --updates 1000 --br_updates 0 --device cpu
```

For the full workflow, run:

```bash
python Letter_network.py --n_players 2 --shared_training
```

Then run:

```bash
python Letter_network.py --n_players 2 --br_training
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
python Letter_network.py \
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
python Letter_network.py \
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
shared_2p_gen0_seed42_updates250.pt
br_seat0_gen0_seed42_updates250.pt
br_seat1_gen0_seed42_updates250.pt
```

Every newly trained shared or BR policy gets the next generation number (`gen`), and its updates are counted from 0. Earlier generations are never overwritten.

The loader selects the finished checkpoint with the highest generation, then the highest `_updates<number>` value. A checkpoint below its planned number of updates belongs to an interrupted training. It is not used as a finished model; the training continues from it when the same stage is started again.

Therefore, when a newly trained model performs worse and should not be retained, archive, rename, or remove all checkpoints of its generation before starting the next iteration. Otherwise, it will be treated as the latest model on the next run.

Training statistics are appended to JSON files such as:

```text
shared_2p_gen0_training_stats.json
br_seat0_gen0_training_stats.json
br_seat1_gen0_training_stats.json
```

Models are tied to the observation and action encoding they were trained with. Two changes make older models incompatible: Prince actions use relative seats (first the acting player, then the opponents), and with 3-4 players the observation contains the ruled-out cards.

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

## Evaluation Against Fixed Players

```bash
python Letter_evaluate.py --n_players 2 --deterministic
```

This plays the newest finished shared policy against two fixed players and changes its seat every match:

- `random` chooses uniformly among the legal actions;
- `rule` is a one-step heuristic that uses only the information its player may know.

`--deterministic` always takes the most likely action; without it, actions are sampled as in training. `--player rule` evaluates the rule-based player itself.

## Monte Carlo Search

`Letter_pimc.py` improves a policy at decision time:

1. deal all cards the player cannot see at random, which gives one possible world;
2. try every legal action in that world and play the round to its end;
3. repeat this for many worlds and choose the action with the best average result.

The simulated players see only their own information, so this is Monte Carlo over random deals rather than strict PIMC with open cards.

```bash
python Letter_pimc.py --rollout model --opponents model_argmax rule \
  --worlds 50 --matches 1000 --workers 3 \
  --belief ./2_player_models/belief_2p_mixed.pt
```

| Argument | Default | Description |
|---|---:|---|
| `--rollout` | `rule` | Who plays the simulations: `random`, `rule`, `model`, or `model_argmax` |
| `--opponents` | `random rule` | Opponents of the evaluation, same choices |
| `--worlds` | `50` | Possible worlds per decision; `0` disables the search |
| `--belief` | none | Belief network that deals the opponent's hand; uniform deal without it |
| `--matches` | `400` | Matches per opponent |
| `--workers` | `3` | Parallel processes; the result does not depend on it |

### Belief Network

A uniform deal ignores that the opponent's play says something about the hand. `Letter_belief.py` trains a small network that predicts the opponent's card from the observation of the acting player:

```bash
python Letter_belief.py --opponent mixed
```

`--opponent` selects whose habits are learned: `model_argmax` (default), `model`, `rule`, or `mixed` (all three). The network supports 2 players only.

Every simulated match is a copy of the environment, and every worker is a separate process with its own PyTorch, so more workers need more memory.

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
- with 3-4 players, the cards each player's hand cannot be (see below)

A centralized critic with privileged hidden information is not used in the reported training design.

### Ruled-Out Cards (3-4 Players)

The environment keeps a public record of cards that a player's hand cannot be. It is updated by:

- a wrong Guard guess;
- a Baron comparison: the winner's card is higher than the loser's, and after a tie both hold a card of which two copies are still unrevealed;
- playing the Prince or the King, because a Countess in hand would have had to be played instead.

The record is cleared when the player may have changed the card, and it moves with the cards when the King swaps two hands. The 2-player observation does not contain it, so that the existing 2-player models still fit.

### Guard Guess Mask (3-4 Players)

The policy may not choose a Guard guess that it can tell is wrong from its own information: the own hand, the public cards, cards it has seen, and the ruled-out cards (`LetterEnv.agent_actions()`). If no target has a possible guess, all guesses stay available, so that the Guard can still be played without effect.

- It is not a rule of the game. People and the fixed players can choose every legal guess.
- It is used in training, evaluation and the browser game. A model trained with the mask should not be used without it.
- It also prevents bluffing, such as guessing the Princess while holding her. The observation does not record who guessed what, so such a bluff would not influence the policy anyway.

## Command-Line Arguments

Common arguments of `Letter_network.py` include:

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
| `--gap` | disabled | Evaluate the gap between the shared policy and the BR policies |
| `--shared_training` | disabled | Train a new shared policy against the BR pool |
| `--br_training` | disabled | Train new randomly initialized BR policies |

Example using the CPU:

```bash
python Letter_network.py \
  --n_players 2 \
  --device cpu \
  --shared_training
```

Example with custom training parameters:

```bash
python Letter_network.py \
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
python Letter_network.py \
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

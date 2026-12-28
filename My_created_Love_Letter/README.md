# Love Letter: a Reinforcement Learning Agent

An agent that learns the card game **Love Letter** by playing against itself, for 2, 3 and 4 players.

Love Letter is a small game (16 cards, one card in hand) built on hidden information: a player has to work out what the others hold from what they play. This project contains:

- the game environment, written from scratch in Python;
- a policy trained by self-play with PPO;
- for 2 players, a search that improves the policy's decisions, helped by a network that predicts the opponent's hand;
- a browser game to play against the agent.

How it works, the training workflow and all options are described in **[TECHNICAL.md](TECHNICAL.md)**.

## Performance

The agent is measured against two fixed players: `random` picks any legal action, `rule` is a simple heuristic that uses the same information as the agent.

### Policy

![Match win rate of the trained policy with 2, 3 and 4 players](images/performance.svg)

| Players | Equal strength | vs `rule` | vs `random` | `rule` itself vs `random` |
|---:|---:|---:|---:|---:|
| 2 | 50% | 58.6% | 96.0% | 96.3% |
| 3 | 33.3% | 50.1% | 88.5% | 88.3% |
| 4 | 25% | 34.7% | 69.7% | 74.1% |

The policy beats the rule-based player with every number of players. With 4 players it wins less often against `random` than the rule-based player does.

### Search (2 Players)

![Match win rate of the policy with and without search](images/search_2p.svg)

| Player | vs the policy | vs `rule` |
|---|---:|---:|
| Policy alone | – | 58.6% ± 0.5% |
| Search, hidden cards dealt uniformly | 50.8% ± 1.6% | 51.7% ± 1.6% |
| Search, hidden cards dealt by the belief network | 63.0% ± 1.5% | 64.4% ± 1.5% |

Search only helps when the hidden hand is guessed well. With uniform deals it is no better than the policy alone.

### Training Progress (4 Players)

![4-player win rate against rule-based players during training](images/training_4p.svg)

The 4-player policy was still improving when its training stopped at 2,000 updates. The 2- and 3-player policies were trained for 1,000 updates.

### How to Read These Numbers

- Values are match win rates, ± is one standard error. The policy always takes its most likely action and changes its seat every match. Policy results use 10,000 matches (standard error about 0.5 points or less; 5,000 for `rule` vs `random` with 3 and 4 players), search results 1,000.
- Only one training seed (42) was used, so the variation between training runs is unknown.
- Both opponents of the search results were also in the training data of the belief network. Play against unknown opponents, including people, was not measured.
- The two uniform-deal results were measured before a small change to how the search decides between equally good actions.

## Quick Start

Python 3.10 or later is needed. Checkpoints are not part of the repository, so train first:

```bash
pip install torch numpy
cd My_created_Love_Letter

# 1. Policy (use --n_players 3 or 4 for more players)
python Letter_network.py --n_players 2 --seed 42 --updates 1000 --br_updates 0 --device cpu

# 2. Belief network for the search (2 players only)
python Letter_belief.py --opponent mixed

# 3. Play in the browser
python Letter_play.py
```

`Letter_play.py` opens `http://127.0.0.1:8765/` and accepts connections from this computer only. Stop it with Ctrl+C. It needs the 2-player policy and the belief network; 3 and 4 players can be chosen as well, against the rule-based player or, once trained, the policy. The page is in Chinese.

The agent decides only from information it may know, and its hand is not sent to the page before the round is over, unless the rules reveal it.

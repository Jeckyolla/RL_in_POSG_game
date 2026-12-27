"""
Belief network for Love Letter (2 players): which card is in the opponent's hand?

Input:  the observation of the player who is about to act (only what this player may know)
Output: probability of each of the 8 cards in the opponent's hand

The uniform deal of Letter_pimc.determinize() gives every unseen card the same chance. The network
learns a correction of it: logits = log(number of unseen copies) + network output. The output starts
at 0, so training starts exactly at the uniform deal, and a card without unseen copies always gets 0.

Training data is self-play: one seat is the observer, the other seat is the opponent whose hand is
predicted. The network therefore learns the habits of that opponent policy. With --opponent mixed it
learns from all of them, the same number of matches each. The observer samples its
actions in half of the matches, so that the data also contains less usual situations.
Decisions where the observer already knows the card (Priest, Baron, King) are skipped.

Examples:
    python Letter_belief.py                       (create data, train, test)
    python Letter_belief.py --opponent mixed      (learn from several opponents)
    python Letter_belief.py --test_only           (test the saved network)
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from Letter_env import LetterEnv
from Letter_evaluate import find_latest_model, rule_policy
from Letter_network import MLP
from Letter_pimc import get_actor, model_choose

POOL_START = 17                             # Observation: deck size (1) + hand (16), then the memory pool (8)
N_CARDS = 8
MATCHES_PER_JOB = 200

OPPONENTS = ["model_argmax", "model", "rule"]

# First match seed of each data set. They are far apart, so no match is in two sets.
SEEDS = {"train": 10_000_000, "val": 20_000_000, "test": 30_000_000}

Data = Tuple[np.ndarray, np.ndarray, np.ndarray]    # observations, real cards (0..7), match seeds


# ------------------------------- Network -------------------------------

class BeliefNet(nn.Module):
    """belief(obs) -> log probability of each card in the opponent's hand, [B, 8]"""
    def __init__(self, obs_dim: int, hidden: Tuple[int, ...] = (128, 128)):
        super().__init__()
        self.mlp = MLP(obs_dim, N_CARDS, hidden)
        nn.init.zeros_(self.mlp.net[-1].weight)
        nn.init.zeros_(self.mlp.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(log_pool(obs) + self.mlp(obs), dim=-1)


def log_pool(obs: torch.Tensor) -> torch.Tensor:
    """log(number of unseen copies of each card), -inf for none. Its softmax is the uniform deal."""
    return torch.log(torch.round(obs[..., POOL_START:POOL_START + N_CARDS] * 16.0))


def save_belief(net: BeliefNet, path: str, obs_dim: int, opponent: str, actor_path: str) -> None:
    torch.save({"state_dict": net.state_dict(), "obs_dim": obs_dim, "opponent": opponent, "actor_path": actor_path}, path)


def load_belief(path: str) -> BeliefNet:
    ckpt = torch.load(path, map_location="cpu")
    net = BeliefNet(ckpt["obs_dim"])
    net.load_state_dict(ckpt["state_dict"])
    return net.eval()


# ------------------------------- Data -------------------------------

def _collect_part(job: Tuple[str, str, int, int]) -> Data:
    """Play matches side by side (top-level function, because Windows has to pickle it)."""
    actor_path, opponent, first_seed, matches = job
    actor = get_actor(actor_path, 2)
    obs_list: List[np.ndarray] = []
    cards: List[int] = []
    seeds: List[int] = []

    running = []                            # (env, observer seat, observer samples?, random numbers, match seed)
    for seed in range(first_seed, first_seed + matches):
        env = LetterEnv(n_players=2, seed=seed, verbose=False)
        running.append((env, seed % 2, seed % 4 < 2, random.Random(f"belief-{seed}"), seed))

    while running:
        groups: Dict[bool, list] = {True: [], False: []}        # argmax? -> matches waiting for the model
        for match in running:
            env, observer, observer_samples, rng, seed = match
            pid = env.current_player
            if pid == observer:
                if env.Player_sure_known[pid][1 - pid] is None:
                    obs_list.append(env.get_observation(pid).numpy())
                    cards.append(env.letters_score[env.get_hand_card(1 - pid)] - 1)
                    seeds.append(seed)
                groups[not observer_samples].append(match)
            elif opponent == "rule":
                env.step(rule_policy(env, pid, env._available_actions(pid, *env.Player_hands[pid]), rng))
            else:
                groups[opponent == "model_argmax"].append(match)
        for deterministic, group in groups.items():
            if group:
                actions = model_choose(actor, [m[0] for m in group], [m[3] for m in group], deterministic)
                for match, action in zip(group, actions):
                    match[0].step(action)
        running = [m for m in running if not m[0].done]

    return np.stack(obs_list), np.array(cards, dtype=np.int64), np.array(seeds, dtype=np.int64)


def collect(actor_path: str, opponent: str, first_seed: int, matches: int, workers: int) -> Data:
    """matches: number of matches per opponent. "mixed" uses every opponent, each with its own match seeds."""
    jobs = []
    for i, opp in enumerate(OPPONENTS if opponent == "mixed" else [opponent]):
        start = first_seed + i * 1_000_000
        jobs += [(actor_path, opp, start + k, min(MATCHES_PER_JOB, matches - k)) for k in range(0, matches, MATCHES_PER_JOB)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_collect_part, jobs))
    return tuple(np.concatenate(col) for col in zip(*parts))


# ------------------------------- Training -------------------------------

@torch.inference_mode()
def log_loss(net: BeliefNet, obs: torch.Tensor, cards: torch.Tensor) -> float:
    return float(nn.functional.nll_loss(net(obs), cards))


def train(train_data: Data, val_data: Data, seed: int, max_epochs: int, patience: int, batch: int = 1024, lr: float = 1e-3) -> BeliefNet:
    """Keep the network of the epoch with the lowest validation loss; stop after patience epochs without progress."""
    torch.manual_seed(seed)
    obs, cards = torch.from_numpy(train_data[0]), torch.from_numpy(train_data[1])
    val_obs, val_cards = torch.from_numpy(val_data[0]), torch.from_numpy(val_data[1])
    net = BeliefNet(obs.shape[1])
    optim = torch.optim.Adam(net.parameters(), lr=lr)

    best = log_loss(net, val_obs, val_cards)
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    best_epoch = 0
    print(f"epoch  0: validation loss {best:.4f} (= uniform deal)")
    for epoch in range(1, max_epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(obs)).split(batch):
            loss = nn.functional.nll_loss(net(obs[idx]), cards[idx])
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item() * len(idx)
        val = log_loss(net, val_obs, val_cards)
        print(f"epoch {epoch:2d}: training loss {total / len(obs):.4f}, validation loss {val:.4f}")
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    print(f"Kept epoch {best_epoch}")
    net.load_state_dict(best_state)
    return net.eval()


# ------------------------------- Test -------------------------------

def mean_se(x: np.ndarray, seeds: np.ndarray) -> Tuple[float, float]:
    """Mean and standard error. Decisions of one match are related, so the error is computed per match."""
    mu = float(x.mean())
    _, match = np.unique(seeds, return_inverse=True)
    sums = np.bincount(match, weights=x - mu)
    return mu, math.sqrt(float((sums ** 2).sum())) / len(x)


def guess_hit(prob: np.ndarray, cards: np.ndarray) -> np.ndarray:
    """Chance to hit when naming the most likely card except Guard (a Guard guess); ties are shared."""
    p = prob[:, 1:]
    best = p > p.max(axis=1, keepdims=True) - 1e-6
    real = np.eye(N_CARDS)[cards][:, 1:]
    return (best * real).sum(axis=1) / best.sum(axis=1)


@torch.inference_mode()
def test(net: BeliefNet, data: Data, title: str) -> None:
    obs, cards, seeds = torch.from_numpy(data[0]), data[1], data[2]
    uniform = torch.softmax(log_pool(obs), dim=-1).double().numpy()
    belief = net(obs).exp().double().numpy()
    rows = np.arange(len(cards))
    print(f"\n=== {title}: {len(cards)} decisions, {len(np.unique(seeds))} matches ===")

    measures = {
        "log loss (lower is better)": lambda p: -np.log(p[rows, cards]),
        "probability given to the real card": lambda p: p[rows, cards],
        "best Guard guess hits": lambda p: guess_hit(p, cards),
    }
    for name, f in measures.items():
        u, b = f(uniform), f(belief)
        diff, se = mean_se(b - u, seeds)
        print(f"{name}: uniform {u.mean():.4f}, network {b.mean():.4f}, difference {diff:+.4f} (SE {se:.4f})")

    print("average probability:  real  uniform  network")
    for i, card in enumerate(LetterEnv(2, seed=0, verbose=False).letters_name_order):
        print(f"  {card:9s} {(cards == i).mean():14.1%} {uniform[:, i].mean():8.1%} {belief[:, i].mean():8.1%}")

    # Calibration: when the network says 40%, is it right 40% of the time?
    p, hit = belief.ravel(), np.eye(N_CARDS)[cards].ravel()
    print("calibration of the network:  predicted  real  (number of predictions)")
    for low, high in zip([0, .05, .1, .2, .3, .5, .7], [.05, .1, .2, .3, .5, .7, 1.01]):
        inside = (p >= low) & (p < high) & (uniform.ravel() > 0)
        if inside.any():
            print(f"  {low:4.0%} ~ {min(high, 1):4.0%} {p[inside].mean():14.1%} {hit[inside].mean():8.1%}  ({inside.sum()})")


def main() -> None:
    p = argparse.ArgumentParser(description="Train a network that predicts the opponent's hand (2 players).")
    p.add_argument("--model", type=str, default="", help="Policy checkpoint (default: newest finished shared model).")
    p.add_argument("--opponent", choices=[*OPPONENTS, "mixed"], default="model_argmax", help="Whose hand is learned.")
    p.add_argument("--matches", type=int, default=20000, help="Training matches per opponent.")
    p.add_argument("--test_matches", type=int, default=4000)
    p.add_argument("--max_epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="", help="Default: ./2_player_models/belief_2p_<opponent>.pt")
    p.add_argument("--test_only", action="store_true")
    args = p.parse_args()

    actor_path = args.model or find_latest_model("./2_player_models", 2)
    out = args.out or f"./2_player_models/belief_2p_{args.opponent}.pt"
    print(f"Policy: {actor_path}\nOpponent whose hand is learned: {args.opponent}")

    if args.test_only:
        net = load_belief(out)
    else:
        start = time.time()
        train_data = collect(actor_path, args.opponent, SEEDS["train"], args.matches, args.workers)
        val_data = collect(actor_path, args.opponent, SEEDS["val"], max(args.matches // 10, 1), args.workers)
        print(f"Data: {len(train_data[1])} training and {len(val_data[1])} validation decisions ({time.time() - start:.0f}s)")
        start = time.time()
        net = train(train_data, val_data, args.seed, args.max_epochs, args.patience)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        save_belief(net, out, train_data[0].shape[1], args.opponent, actor_path)
        print(f"Saved {out} ({time.time() - start:.0f}s)")
        net = load_belief(out)              # Test exactly what was saved

    # Opponents that were not in the training data show how far the learned habits carry over
    for opp in OPPONENTS:
        test(net, collect(actor_path, opp, SEEDS["test"], args.test_matches, args.workers), f"test vs {opp}")


if __name__ == "__main__":
    main()

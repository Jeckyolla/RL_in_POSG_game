"""
Evaluate a trained shared policy against fixed opponents.

One seat is played by the evaluated player, all other seats by the opponent. The evaluated player
changes seat every match, so the first-player advantage cancels out.

Examples:
    python Letter_evaluate.py --n_players 2
    python Letter_evaluate.py --n_players 2 --opponents random --matches 20000
    python Letter_evaluate.py --model ./2_player_models/shared_2p_gen0_seed42_updates50.pt
    python Letter_evaluate.py --player random          (baseline without a model)
"""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import time
from typing import Callable, Dict, List, Tuple

import torch

from Letter_env import LetterEnv
from Letter_network import Actor

FixedPolicy = Callable[[LetterEnv, int, List[int], random.Random], int]


# ------------------------------- Fixed players -------------------------------

def random_policy(env: LetterEnv, pid: int, legal: List[int], rng: random.Random) -> int:
    """Uniform over the legal actions (every Guard guess counts as one action)."""
    return rng.choice(legal)


def rule_policy(env: LetterEnv, pid: int, legal: List[int], rng: random.Random) -> int:
    """
    Simple one-step heuristic. It only uses what this player may know: the own hand, the public
    cards and the cards seen through Priest/Baron/King. It never reads another player's hand.
    """
    score = env.letters_score
    pool = env.get_player_memory_pool(pid)
    total = sum(pool.values())

    def prob(target: int, card: str) -> float:
        """Probability that target holds card."""
        known = env.Player_sure_known[pid][target]
        if known is not None:
            return 1.0 if known == card else 0.0
        return pool[card] / total if total > 0 else 0.0

    def value(action: int) -> float:
        act = env._decode_action(pid, action)
        card, target, guess = act["card"], act["target"], act["guess"]
        hand = list(env.Player_hands[pid])
        hand.remove(card)
        kept = hand[0]                      # the card that stays in hand
        v = -0.02 * score[card]             # prefer to keep high cards
        if card == "Princess":
            return -10.0
        if card == "Handmaid":
            return v + 0.15
        if target is None:                  # Countess or a card without effect
            return v
        if card == "Guard":
            return v + prob(target, guess)
        if card == "Priest":
            return v + (0.05 if env.Player_sure_known[pid][target] is None else 0.0)
        if card == "Baron":
            win = sum(prob(target, c) for c in score if score[c] < score[kept])
            lose = sum(prob(target, c) for c in score if score[c] > score[kept])
            return v + win - lose
        if card == "Prince":
            if target == pid:
                return v - (10.0 if kept == "Princess" else 0.05 * score[kept])
            return v + prob(target, "Princess")
        if card == "King":
            expected = sum(prob(target, c) * score[c] for c in score)
            return v + 0.05 * (expected - score[kept])
        return v

    values = [value(a) for a in legal]
    best = max(values)
    return rng.choice([a for a, v in zip(legal, values) if v > best - 1e-9])


FIXED_POLICIES: Dict[str, FixedPolicy] = {"random": random_policy, "rule": rule_policy}


# ------------------------------- Model -------------------------------

def find_latest_model(folder: str, n_players: int) -> str:
    """Newest finished shared checkpoint: highest generation first, then highest updates."""
    pattern = re.compile(rf"^shared_{n_players}p_gen(\d+)_seed.*_updates(\d+)\.pt$")
    found = []
    for name in (os.listdir(folder) if os.path.isdir(folder) else []):
        m = pattern.match(name)
        if m:
            found.append((int(m.group(1)), int(m.group(2)), os.path.join(folder, name)))
    for _, updates, path in sorted(found, reverse=True):
        target = torch.load(path, map_location="cpu").get("target_updates")
        if target is None or updates >= target:
            return path
    raise FileNotFoundError(f"No finished shared_{n_players}p model in {folder}. Train one first or pass --model.")


def load_actor(path: str, env: LetterEnv) -> Actor:
    actor = Actor(env.observation_space, env.action_space, hidden=(256, 256))
    actor.load_state_dict(torch.load(path, map_location="cpu")["actor_state_dict"])
    return actor.eval()


@torch.inference_mode()
def model_actions(actor: Actor, obs: List[torch.Tensor], legal: List[List[int]], deterministic: bool, gen: torch.Generator) -> List[int]:
    """Actions for a batch of observations, using the legal-action softmax of the training."""
    logits = actor(torch.stack(obs))
    mask = torch.zeros_like(logits, dtype=torch.bool)
    for i, actions in enumerate(legal):
        mask[i, actions] = True
    logits = logits.masked_fill(~mask, float("-inf"))
    if deterministic:
        return logits.argmax(dim=-1).tolist()
    return torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=gen).squeeze(1).tolist()


# ------------------------------- Evaluation -------------------------------

def evaluate(n_players: int, player, opponent: FixedPolicy, matches: int, seed: int, deterministic: bool = False, batch: int = 256) -> Dict[str, list]:
    """
    player: an Actor or a fixed policy. Many matches run side by side so that the network can
    process their observations in one batch.
    Returns, for each seat of the evaluated player, [matches, match wins, rounds, round wins].
    """
    result = [[0, 0, 0, 0] for _ in range(n_players)]
    gen = torch.Generator().manual_seed(seed)
    next_match = 0
    running: List[Tuple[LetterEnv, int, random.Random]] = []

    while True:
        while len(running) < batch and next_match < matches:
            env = LetterEnv(n_players=n_players, seed=seed + next_match, verbose=False)
            # The players' random numbers are independent of the deck's random numbers
            running.append((env, next_match % n_players, random.Random(f"players-{seed + next_match}")))
            next_match += 1
        if not running:
            return result

        waiting, obs, legal_lists = [], [], []
        moves: List[Tuple[int, int]] = []
        for i, (env, seat, rng) in enumerate(running):
            pid = env.current_player
            legal = env._available_actions(pid, *env.Player_hands[pid])
            if pid != seat:
                moves.append((i, opponent(env, pid, legal, rng)))
            elif isinstance(player, torch.nn.Module):
                waiting.append(i)
                obs.append(env.get_observation(pid))
                legal_lists.append(env.agent_actions(pid))      # Same choice as in the training
            else:
                moves.append((i, player(env, pid, legal, rng)))
        if waiting:
            moves += zip(waiting, model_actions(player, obs, legal_lists, deterministic, gen))

        for i, action in moves:
            env, seat, _ = running[i]
            _, done, info = env.step(action)
            if info["round winners"] is not None:
                result[seat][2] += 1
                result[seat][3] += seat in info["round winners"]
            if done:
                result[seat][0] += 1
                result[seat][1] += env.game_winner == seat
        running = [r for r in running if not r[0].done]


def summary(wins: int, total: int) -> str:
    """Win rate with standard error and 95% Wilson confidence interval."""
    if total == 0:
        return "no data"
    p, z = wins / total, 1.96
    se = math.sqrt(p * (1 - p) / total)
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return f"{p:7.2%}  (SE {se:.2%}, 95% CI {center - half:.2%} ~ {center + half:.2%}, {wins}/{total})"


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a Love Letter policy against fixed opponents.")
    p.add_argument("--n_players", type=int, default=2)
    p.add_argument("--player", choices=["model", *FIXED_POLICIES], default="model", help="Who is evaluated.")
    p.add_argument("--model", type=str, default="", help="Checkpoint path (default: newest finished shared model).")
    p.add_argument("--opponents", nargs="+", choices=list(FIXED_POLICIES), default=list(FIXED_POLICIES))
    p.add_argument("--matches", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1_000_000)
    p.add_argument("--deterministic", action="store_true", help="Always take the most likely action instead of sampling.")
    args = p.parse_args()

    if args.player == "model":
        path = args.model or find_latest_model(f"./{args.n_players}_player_models", args.n_players)
        player = load_actor(path, LetterEnv(args.n_players, seed=0, verbose=False))
        name = f"{path} ({'argmax' if args.deterministic else 'sampling'})"
    else:
        player, name = FIXED_POLICIES[args.player], args.player

    print(f"Player: {name}\n{args.n_players} players, equal strength = {1 / args.n_players:.1%} match win rate")
    for opp in args.opponents:
        start = time.time()
        res = evaluate(args.n_players, player, FIXED_POLICIES[opp], args.matches, args.seed, args.deterministic)
        total = [sum(col) for col in zip(*res)]
        print(f"\n=== vs {opp} ({time.time() - start:.0f}s) ===")
        print(f"match win rate: {summary(total[1], total[0])}")
        print(f"round win rate: {total[3] / max(total[2], 1):7.2%}  ({total[3]}/{total[2]} rounds, ties count as a win)")
        for seat, r in enumerate(res):
            print(f"  seat {seat} match win rate: {summary(r[1], r[0])}")


if __name__ == "__main__":
    main()

"""
PIMC (Perfect Information Monte Carlo) for Love Letter.

Step 1: build "possible worlds" from what one player is allowed to know.
    clone_env()     copy a running match, so a simulation never touches the real one
    unseen_cards()  the cards whose position the player does not know
    determinize()   clone the match and deal the unseen cards again at random

Step 2: choose an action by playing every legal action in the same possible worlds.
    play_out()             play one world to the end of the round with a fixed policy
    pimc_action_values()   average round result of every legal action
    make_pimc_policy()     wrap it into a policy that Letter_evaluate.evaluate() can use

Step 3: let the trained model play the simulations instead of the rule player.
    model_choose()               actions of the model for many matches in one batch
    pimc_action_values_model()   same as pimc_action_values(), all simulations run side by side

Step 4: deal the opponent's hand with the belief network of Letter_belief.py (2 players, --belief).
    belief_probs()         probability of each card in the opponent's hand
Without --belief every unseen card has the same chance, as before.

Both players in a simulation are played by a policy that only sees its own information, so
this is Monte Carlo with random deals, not yet the strict PIMC that searches with open cards.

Policy names: random, rule, model (samples like in training), model_argmax (most likely action)

Examples:
    python Letter_pimc.py                                     (evaluate against random and rule)
    python Letter_pimc.py --opponents rule --worlds 100 --matches 1000 --workers 3
    python Letter_pimc.py --rollout model --opponents model_argmax      (model + search vs model)
    python Letter_pimc.py --rollout model --opponents rule --worlds 0   (model without search)
    python Letter_pimc.py --rollout model --opponents model_argmax --belief ./2_player_models/belief_2p_model_argmax.pt
    python Letter_pimc.py --check                             (show one example and check the deals)
"""
from __future__ import annotations

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import List, Optional, Tuple

import torch

from Letter_env import LetterEnv
from Letter_evaluate import FIXED_POLICIES, FixedPolicy, evaluate, find_latest_model, load_actor, rule_policy, summary
from Letter_network import Actor

MODEL_POLICIES = ["model", "model_argmax"]


# ------------------------------- Clone -------------------------------

def clone_env(env: LetterEnv, rng: random.Random) -> LetterEnv:
    """
    Copy a running match. Much cheaper than copy.deepcopy(), because the constant tables
    (letters_init, letters_score, ...) are shared and only the changing state is copied.

    The clone gets its own random numbers. Copying env._rng would let the simulation draw exactly
    the cards that the real match is going to draw, which is cheating.
    """
    new = object.__new__(LetterEnv)         # Skip __init__(), it would deal a new match
    new.__dict__.update(env.__dict__)       # Numbers, strings and constant tables
    new._rng = random.Random(rng.getrandbits(64))
    new.verbose = False

    # Match state
    new.Player_tokens = env.Player_tokens.copy()

    # Card state
    new.letters = env.letters.copy()
    new.Public_memory = env.Public_memory.copy()
    new.face_up_removed = env.face_up_removed.copy()

    # Player states
    new.Player_hands = [hand.copy() for hand in env.Player_hands]
    new.Player_lives = env.Player_lives.copy()
    new.Player_played = env.Player_played.copy()
    new.Player_protected = env.Player_protected.copy()
    new.Player_discard_sum = env.Player_discard_sum.copy()
    new.Player_sure_known = [known.copy() for known in env.Player_sure_known]
    new.Player_ruled_out = [cards.copy() for cards in env.Player_ruled_out]
    return new


# ------------------------------- Determinization -------------------------------

def unseen_cards(env: LetterEnv, player_id: int) -> List[str]:
    """
    The cards that player_id has not located yet, e.g. ["Guard", "Guard", "Prince", ...].
    They are the unknown opponents' hands + the burn card + the deck, in an unknown order.
    """
    pool = env.get_player_memory_pool(player_id)
    return [card for card, count in pool.items() for _ in range(count)]


def determinize(env: LetterEnv, player_id: int, rng: random.Random, belief: Optional[List[float]] = None) -> LetterEnv:
    """
    Return a clone in which every card hidden from player_id is dealt again at random.
    The result is one possible world: it agrees with everything player_id knows.

    Call it when player_id is about to act (two cards in hand).
    Only the memory pool is used to deal the cards, the real hidden cards are never read.

    belief: probability of each card (in the order of letters_name_order) in the opponent's hand,
    2 players only. The burn card and the deck are still dealt uniformly from the remaining cards.
    """
    if env.done or env.current_player != player_id or "No" in env.Player_hands[player_id]:
        raise ValueError("determinize() should be called when player_id is about to act.")

    cards = unseen_cards(env, player_id)
    rng.shuffle(cards)

    new = clone_env(env, rng)

    # 1. Opponents' hands: keep the cards player_id knows for sure, deal the others
    for tid in range(env.n_players):
        if tid == player_id or not env.Player_lives[tid]:
            continue
        known = env.Player_sure_known[player_id][tid]
        if known is not None:
            card = known
        elif belief is not None:
            card = rng.choices(env.letters_name_order, weights=belief)[0]
            cards.remove(card)
        else:
            card = cards.pop()
        new.Player_hands[tid] = [card, "No"]

        # An opponent who has seen tid's hand must have seen the card that was dealt here (3+ players)
        for obs in range(env.n_players):
            if obs != player_id and env.Player_sure_known[obs][tid] is not None:
                new.Player_sure_known[obs][tid] = card

    # 2. Burn card
    new.the_remove_card = cards.pop()

    # 3. Everything left is the deck. No order is needed, because draw_letter() draws at random
    if len(cards) != env.left_letters_count:
        raise RuntimeError(f"Deck size mismatch: dealt={len(cards)} expected={env.left_letters_count}")
    new.letters = {card: 0 for card in env.letters_init}
    for card in cards:
        new.letters[card] += 1

    return new


# ------------------------------- Decision -------------------------------

def play_out(env: LetterEnv, player_id: int, action: int, policy: FixedPolicy, rng: random.Random) -> float:
    """
    Play action, then let policy play every seat until the round ends. env is changed, pass a clone.
    Returns player_id's result: 1 = won alone, 0 = lost, 1 / number of winners = full tie.
    """
    while True:
        _, _, info = env.step(action)
        winners = info["round winners"]
        if winners is not None:
            return 1.0 / len(winners) if player_id in winners else 0.0
        pid = env.current_player
        action = policy(env, pid, env._available_actions(pid, *env.Player_hands[pid]), rng)


def pimc_action_values(env: LetterEnv, player_id: int, legal: List[int], rng: random.Random, n_worlds: int, policy: FixedPolicy = rule_policy, belief: Optional[List[float]] = None) -> List[float]:
    """
    Average round result of every legal action over n_worlds possible worlds.

    Every action is tried in the same worlds and with the same random numbers. A lucky deal then
    helps all actions alike, so fewer worlds are needed to see which action is better.
    """
    totals = [0.0] * len(legal)
    for _ in range(n_worlds):
        world = determinize(env, player_id, rng, belief)
        world_seed = rng.getrandbits(64)
        for i, action in enumerate(legal):
            world_rng = random.Random(world_seed)       # Same draws and same choices for every action
            totals[i] += play_out(clone_env(world, world_rng), player_id, action, policy, world_rng)
    return [total / n_worlds for total in totals]


# ------------------------------- Model in the simulations -------------------------------

@torch.inference_mode()
def model_choose(actor: Actor, envs: List[LetterEnv], rngs: List[random.Random], deterministic: bool) -> List[int]:
    """
    The model's action for the current player of every match in envs, computed in one batch.
    Each match uses its own random numbers, so its result does not depend on the rest of the batch.
    """
    obs = torch.stack([env.get_observation(env.current_player) for env in envs])
    logits = actor(obs)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    for i, env in enumerate(envs):
        mask[i, env.agent_actions(env.current_player)] = True
    logits = logits.masked_fill(~mask, float("-inf"))
    if deterministic:
        return logits.argmax(dim=-1).tolist()

    # Sampling: the first action whose cumulative probability is above a random number
    cumulative = torch.softmax(logits.double(), dim=-1).cumsum(dim=-1)
    u = torch.tensor([[rng.random()] for rng in rngs], dtype=torch.float64) * cumulative[:, -1:]
    return (cumulative > u).int().argmax(dim=-1).tolist()


def make_model_policy(actor: Actor, deterministic: bool) -> FixedPolicy:
    """Let the model play one match at a time, e.g. as an opponent in evaluate()."""
    def _policy(env: LetterEnv, pid: int, legal: List[int], rng: random.Random) -> int:
        return model_choose(actor, [env], [rng], deterministic)[0]

    return _policy


def pimc_action_values_model(env: LetterEnv, player_id: int, legal: List[int], rng: random.Random, n_worlds: int, actor: Actor, deterministic: bool, belief: Optional[List[float]] = None) -> List[float]:
    """
    Same worlds and same results as pimc_action_values() with make_model_policy(), but faster:
    all simulations (n_worlds * legal actions) advance together, so the network is called once per
    step for all of them instead of once per simulation.
    """
    totals = [0.0] * len(legal)
    running = []                            # (world, its random numbers, index of the tried action)
    actions = []                            # Next action of every running simulation
    for _ in range(n_worlds):
        world = determinize(env, player_id, rng, belief)
        world_seed = rng.getrandbits(64)
        for i, action in enumerate(legal):
            world_rng = random.Random(world_seed)       # Same draws and same choices for every action
            running.append((clone_env(world, world_rng), world_rng, i))
            actions.append(action)

    while running:
        still_running = []
        for (world, world_rng, i), action in zip(running, actions):
            _, _, info = world.step(action)
            winners = info["round winners"]
            if winners is None:
                still_running.append((world, world_rng, i))
            elif player_id in winners:
                totals[i] += 1.0 / len(winners)
        running = still_running
        if running:
            actions = model_choose(actor, [r[0] for r in running], [r[1] for r in running], deterministic)
    return [total / n_worlds for total in totals]


# ------------------------------- Policies -------------------------------

@lru_cache(maxsize=None)
def get_actor(path: str, n_players: int) -> Actor:
    """Load a model once per process."""
    torch.set_num_threads(1)                # The matches already run in several processes
    return load_actor(path, LetterEnv(n_players, seed=0, verbose=False))


@lru_cache(maxsize=None)
def get_belief(path: str) -> torch.nn.Module:
    """Load a belief network once per process."""
    from Letter_belief import load_belief   # Here, because Letter_belief imports this file
    torch.set_num_threads(1)
    return load_belief(path)


@torch.inference_mode()
def belief_probs(net: torch.nn.Module, env: LetterEnv, player_id: int) -> Optional[List[float]]:
    """Probability of each card in the opponent's hand, None if player_id already knows the card."""
    if env.n_players != 2:
        raise ValueError("The belief network supports 2 players only.")
    if env.Player_sure_known[player_id][1 - player_id] is not None:
        return None
    return net(env.get_observation(player_id).unsqueeze(0))[0].exp().tolist()


def get_policy(name: str, model_path: str, n_players: int) -> FixedPolicy:
    """Policy without search: random, rule, model or model_argmax."""
    if name in MODEL_POLICIES:
        return make_model_policy(get_actor(model_path, n_players), deterministic=name == "model_argmax")
    return FIXED_POLICIES[name]


def make_pimc_policy(n_worlds: int, rollout: str = "rule", model_path: str = "", belief_path: str = "") -> FixedPolicy:
    """
    Policy that takes the action with the best average result (ties are decided by the rollout policy).
    rollout: the name of the policy that plays the simulations.
    belief_path: belief network that deals the opponent's hand (empty = uniform deal).
    """
    def _policy(env: LetterEnv, pid: int, legal: List[int], rng: random.Random) -> int:
        if len(legal) == 1:
            return legal[0]                 # Nothing to decide, e.g. forced Countess
        belief = belief_probs(get_belief(belief_path), env, pid) if belief_path else None
        if rollout in MODEL_POLICIES:
            actor = get_actor(model_path, env.n_players)
            values = pimc_action_values_model(env, pid, legal, rng, n_worlds, actor, rollout == "model_argmax", belief)
        else:
            values = pimc_action_values(env, pid, legal, rng, n_worlds, FIXED_POLICIES[rollout], belief)
        best = max(values)
        tied = [a for a, v in zip(legal, values) if v > best - 1e-9]
        if len(tied) == 1:
            return tied[0]

        # Let the rollout policy decide between equal actions. When every simulation is lost, all
        # actions have the value 0, and a random choice could give up at once by playing the Princess.
        if rollout in MODEL_POLICIES:
            with torch.inference_mode():
                logits = actor(env.get_observation(pid))[tied]
            return tied[int(logits.argmax())]
        return FIXED_POLICIES[rollout](env, pid, tied, rng)

    return _policy


# ------------------------------- Evaluation -------------------------------

def _evaluate_part(job: Tuple[int, str, int, int, int, str, str, str]) -> List[List[int]]:
    """One worker's share of the matches (top-level function, because Windows has to pickle it)."""
    n_players, opponent, matches, seed, n_worlds, rollout, model_path, belief_path = job
    if n_worlds > 0:
        player = make_pimc_policy(n_worlds, rollout, model_path, belief_path)
    else:
        player = get_policy(rollout, model_path, n_players)     # No search: the policy itself plays
    return evaluate(n_players, player, get_policy(opponent, model_path, n_players), matches, seed)


def evaluate_pimc(n_players: int, opponent: str, matches: int, seed: int, n_worlds: int, workers: int, rollout: str = "rule", model_path: str = "", belief_path: str = "") -> List[List[int]]:
    """
    Same result format as evaluate(). The matches are split into small parts for several processes.
    Every match has its own seed, so the result does not depend on the number of workers.
    """
    part = 10 * n_players                   # A multiple of n_players keeps the seat order of evaluate()
    jobs = [(n_players, opponent, min(part, matches - k), seed + k, n_worlds, rollout, model_path, belief_path) for k in range(0, matches, part)]
    result = [[0, 0, 0, 0] for _ in range(n_players)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_evaluate_part, jobs):
            for seat in range(n_players):
                result[seat] = [a + b for a, b in zip(result[seat], res[seat])]
    return result


# ------------------------------- Example / Test -------------------------------

def show_example(seed: int = 1, n_worlds: int = 5) -> None:
    """Print one real situation and some possible worlds of the acting player."""
    rng = random.Random(seed)
    env = LetterEnv(n_players=2, seed=seed, verbose=False)
    pid = env.current_player
    opp = 1 - pid
    print(f"Player {pid} hand: {env.Player_hands[pid]}, face-up removed: {env.face_up_removed}")
    print(f"Unseen cards: {unseen_cards(env, pid)}")
    print(f"Real world (hidden from player {pid}): opponent={env.get_hand_card(opp)}, burn={env.the_remove_card}")
    for i in range(n_worlds):
        world = determinize(env, pid, rng)
        deck = world._available_letters()
        print(f"World {i}: opponent={world.get_hand_card(opp)}, burn={world.the_remove_card}, deck={deck}")


def check_random_matches(n_players: int, matches: int, seed: int = 0) -> int:
    """Random matches: in every world all 16 cards must exist exactly once. Returns the number of worlds."""
    rng = random.Random(seed)
    worlds = 0
    for m in range(matches):
        env = LetterEnv(n_players=n_players, seed=seed + m, verbose=False)
        while not env.done:
            pid = env.current_player
            world = determinize(env, pid, rng)
            worlds += 1

            # Public cards + living players' hands + burn card + deck = the complete card set
            total = {c: env.letters_init[c] - world.Public_memory[c] + world.letters[c] for c in env.letters_init}
            total[world.the_remove_card] += 1
            for tid in range(n_players):
                if world.Player_lives[tid]:
                    for card in world.Player_hands[tid]:
                        if card != "No":
                            total[card] += 1
            if total != env.letters_init:
                raise RuntimeError(f"Wrong card count in a world: {total}")

            env.step(rng.choice(env._available_actions(pid, *env.Player_hands[pid])))
    return worlds


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the Monte Carlo player against fixed opponents.")
    p.add_argument("--n_players", type=int, default=2)
    names = [*FIXED_POLICIES, *MODEL_POLICIES]
    p.add_argument("--opponents", nargs="+", choices=names, default=list(FIXED_POLICIES))
    p.add_argument("--rollout", choices=names, default="rule", help="Who plays the simulations.")
    p.add_argument("--model", type=str, default="", help="Checkpoint path (default: newest finished shared model).")
    p.add_argument("--belief", type=str, default="", help="Belief network that deals the opponent's hand (default: uniform deal).")
    p.add_argument("--matches", type=int, default=400)
    p.add_argument("--worlds", type=int, default=50, help="Possible worlds per decision (0 = no search, the rollout policy itself plays).")
    p.add_argument("--workers", type=int, default=3, help="Parallel processes.")
    p.add_argument("--seed", type=int, default=1_000_000)
    p.add_argument("--check", action="store_true", help="Only show one example and check the deals.")
    args = p.parse_args()

    if args.check:
        show_example()
        for n in (2, 3, 4):
            print(f"{n} players: {check_random_matches(n, matches=200)} worlds checked, all correct")
        return

    if args.belief and (args.n_players != 2 or args.worlds <= 0):
        p.error("--belief needs 2 players and --worlds above 0.")

    model_path = args.model
    if not model_path and any(name in MODEL_POLICIES for name in [args.rollout, *args.opponents]):
        model_path = find_latest_model(f"./{args.n_players}_player_models", args.n_players)

    if args.worlds > 0:
        print(f"Player: Monte Carlo, {args.worlds} worlds per decision, simulations played by {args.rollout}")
    else:
        print(f"Player: {args.rollout} without search")
    if model_path:
        print(f"Model: {model_path}")
    if args.worlds > 0:
        print(f"Opponent's hand dealt by: {args.belief or 'uniform deal'}")
    print(f"{args.n_players} players, equal strength = {1 / args.n_players:.1%} match win rate")
    for opp in args.opponents:
        start = time.time()
        res = evaluate_pimc(args.n_players, opp, args.matches, args.seed, args.worlds, args.workers, args.rollout, model_path, args.belief)
        total = [sum(col) for col in zip(*res)]
        print(f"\n=== vs {opp} ({time.time() - start:.0f}s) ===")
        print(f"match win rate: {summary(total[1], total[0])}")
        print(f"round win rate: {total[3] / max(total[2], 1):7.2%}  ({total[3]}/{total[2]} rounds, ties count as a win)")
        for seat, r in enumerate(res):
            print(f"  seat {seat} match win rate: {summary(r[1], r[0])}")


if __name__ == "__main__":
    main()

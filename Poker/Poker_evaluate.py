from __future__ import annotations
from typing import Dict, List, Tuple

import argparse
import numpy as np
import torch

from Poker_env import (TexasHoldemObsWrapper,build_visible_obs,build_knowledge_obs,)
from Poker_network import (Actor,build_actor_critic,select_action,)

ACTION_NAMES = [
    "fold",
    "check_call",
    "raise_half_pot",
    "raise_pot",
    "all_in",
]

def empty_eval_stats() -> Dict[str, np.ndarray | float | int]:
    return {
        "visible_action_count": np.zeros(len(ACTION_NAMES), dtype=np.int64),
        "knowledge_action_count": np.zeros(len(ACTION_NAMES), dtype=np.int64),
        "visible_legal_count": np.zeros(len(ACTION_NAMES), dtype=np.int64),
        "knowledge_legal_count": np.zeros(len(ACTION_NAMES), dtype=np.int64),
        "visible_entropy_sum": 0.0,
        "knowledge_entropy_sum": 0.0,
        "visible_max_prob_sum": 0.0,
        "knowledge_max_prob_sum": 0.0,
        "visible_decisions": 0,
        "knowledge_decisions": 0,
    }


def merge_eval_stats(dst: Dict, src: Dict) -> None:
    for k, v in src.items():
        if isinstance(v, np.ndarray):
            dst[k] += v
        else:
            dst[k] += v

@torch.no_grad()
def legal_policy_distribution_stats(actor: Actor,obs_t: torch.Tensor,legal_action_ids: List[int],) -> Tuple[float, float]:
    if obs_t.dim() != 1:
        obs_t = obs_t.view(-1)

    logits = actor(obs_t)
    if logits.dim() != 1:
        logits = logits.view(-1)

    legal_idx = torch.tensor(legal_action_ids, dtype=torch.long, device=logits.device)
    legal_logits = logits.index_select(0, legal_idx)
    probs = torch.softmax(legal_logits, dim=-1)

    entropy = -(probs * torch.log(probs + 1e-8)).sum()
    max_prob = torch.max(probs)

    return float(entropy.item()), float(max_prob.item())

def update_decision_stats(stats: Dict,obs_mode: str,action_id: int,legal_action_ids: List[int],entropy: float,max_prob: float,) -> None:
    prefix = "visible" if obs_mode == "visible" else "knowledge"

    stats[f"{prefix}_action_count"][int(action_id)] += 1
    for a in legal_action_ids:
        stats[f"{prefix}_legal_count"][int(a)] += 1

    stats[f"{prefix}_entropy_sum"] += float(entropy)
    stats[f"{prefix}_max_prob_sum"] += float(max_prob)
    stats[f"{prefix}_decisions"] += 1

def build_obs_for_mode(env, state, player_id: int, obs_mode: str) -> np.ndarray:
    raw_obs = state["raw_obs"]

    if obs_mode == "visible":
        return build_visible_obs(
            raw_obs=raw_obs,
            player_id=player_id,
            init_stack=env.init_stack,
        )

    if obs_mode == "knowledge":
        return build_knowledge_obs(
            raw_obs=raw_obs,
            player_id=player_id,
            action_history=env.action_history,
            action_summary_counts=env.action_summary_counts,
            init_stack=env.init_stack,
        )

    raise ValueError(f"Unknown obs_mode: {obs_mode}")

def load_actor(ckpt_path: str,obs_mode: str,env,device: torch.device,) -> Actor:
    actor, _ = build_actor_critic(env, obs_mode=obs_mode)
    ckpt = torch.load(ckpt_path, map_location=device)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.to(device)
    actor.eval()
    return actor

@torch.no_grad()
def run_one_match(seed: int,seat0_actor: Actor,seat0_mode: str,seat1_actor: Actor,seat1_mode: str,deterministic: bool,device: torch.device,) -> Tuple[np.ndarray, Dict]:
    env = TexasHoldemObsWrapper(seed=seed, obs_mode="visible")

    _, legal_action_ids, player_id, state = env.reset()

    actors = [seat0_actor, seat1_actor]
    modes = [seat0_mode, seat1_mode]

    match_stats = empty_eval_stats()

    while True:
        pid = int(player_id)
        obs_np = build_obs_for_mode(
            env=env,
            state=state,
            player_id=pid,
            obs_mode=modes[pid],
        )

        expected_dim = int(actors[pid].obs_dim)
        actual_dim = int(obs_np.shape[0])

        if actual_dim != expected_dim:
            raise RuntimeError(
                f"obs dim mismatch: pid={pid}, mode={modes[pid]}, "
                f"got={actual_dim}, expected={expected_dim}, "
                f"actor_obs_mode={actors[pid].obs_mode}"
            )

        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)

        entropy, max_prob = legal_policy_distribution_stats(
            actor=actors[pid],
            obs_t=obs_t,
            legal_action_ids=legal_action_ids,
        )

        action_id, _, _ = select_action(
            env=env,
            observation=obs_t,
            player_id=pid,
            actor=actors[pid],
            deterministic=deterministic,
            legal_action_ids=legal_action_ids,
        )

        update_decision_stats(
            stats=match_stats,
            obs_mode=modes[pid],
            action_id=action_id,
            legal_action_ids=legal_action_ids,
            entropy=entropy,
            max_prob=max_prob,
        )
        
        step_out = env.step(action_id)

        if step_out.done:
            payoffs = step_out.payoffs
            if payoffs is None:
                payoffs = env.get_payoffs()
            return np.asarray(payoffs, dtype=np.float32), match_stats

        state = step_out.state
        player_id = step_out.player_id
        legal_action_ids = step_out.legal_action_ids

def evaluate(visible_ckpt: str,knowledge_ckpt: str,num_matches: int,base_seed: int,deterministic: bool,device: str | None,) -> Dict[str, float]:
    if device is None:
        device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_t = torch.device(device)

    dummy_env = TexasHoldemObsWrapper(seed=base_seed, obs_mode="visible")

    visible_actor = load_actor(visible_ckpt, "visible", dummy_env, device_t)
    knowledge_actor = load_actor(knowledge_ckpt, "knowledge", dummy_env, device_t)

    visible_payoffs: List[float] = []
    knowledge_payoffs: List[float] = []

    eval_stats = empty_eval_stats()

    visible_as_p0: List[float] = []
    visible_as_p1: List[float] = []
    knowledge_as_p0: List[float] = []
    knowledge_as_p1: List[float] = []

    for i in range(num_matches):
        seed = base_seed + i * 1145

        # Match A: visible = P0, knowledge = P1
        payoff_a, stats_a = run_one_match(
            seed=seed,
            seat0_actor=visible_actor,
            seat0_mode="visible",
            seat1_actor=knowledge_actor,
            seat1_mode="knowledge",
            deterministic=deterministic,
            device=device_t,
        )
        merge_eval_stats(eval_stats, stats_a)

        visible_payoffs.append(float(payoff_a[0]))
        knowledge_payoffs.append(float(payoff_a[1]))
        visible_as_p0.append(float(payoff_a[0]))
        knowledge_as_p1.append(float(payoff_a[1]))

        # Match B: knowledge = P0, visible = P1
        payoff_b, stats_b = run_one_match(
            seed=seed,
            seat0_actor=knowledge_actor,
            seat0_mode="knowledge",
            seat1_actor=visible_actor,
            seat1_mode="visible",
            deterministic=deterministic,
            device=device_t,
        )
        merge_eval_stats(eval_stats, stats_b)

        knowledge_payoffs.append(float(payoff_b[0]))
        visible_payoffs.append(float(payoff_b[1]))
        knowledge_as_p0.append(float(payoff_b[0]))
        visible_as_p1.append(float(payoff_b[1]))

    visible_mean = float(np.mean(visible_payoffs))
    knowledge_mean = float(np.mean(knowledge_payoffs))

    def build_policy_log(prefix: str) -> Dict[str, float]:
        action_count = eval_stats[f"{prefix}_action_count"].astype(np.float64)
        legal_count = eval_stats[f"{prefix}_legal_count"].astype(np.float64)
        decisions = max(1, int(eval_stats[f"{prefix}_decisions"]))

        total_actions = max(1.0, float(np.sum(action_count)))

        out: Dict[str, float] = {}

        for i, name in enumerate(ACTION_NAMES):
            out[f"{prefix}_{name}_rate"] = float(action_count[i]) / total_actions

        all_in_id = 4
        out[f"{prefix}_all_in_given_legal_rate"] = (
            float(action_count[all_in_id]) / float(legal_count[all_in_id])
            if legal_count[all_in_id] > 0.0
            else 0.0
        )

        out[f"{prefix}_avg_entropy"] = float(eval_stats[f"{prefix}_entropy_sum"]) / decisions
        out[f"{prefix}_avg_max_prob"] = float(eval_stats[f"{prefix}_max_prob_sum"]) / decisions
        out[f"{prefix}_decisions"] = float(decisions)

        return out

    visible_policy_log = build_policy_log("visible")
    knowledge_policy_log = build_policy_log("knowledge")

    return {
        "num_matches_per_seat": num_matches,
        "total_matches": num_matches * 2,
        "deterministic": float(deterministic),

        "visible_avg_payoff": visible_mean,
        "knowledge_avg_payoff": knowledge_mean,
        "knowledge_minus_visible": knowledge_mean - visible_mean,

        "visible_as_p0_avg_payoff": float(np.mean(visible_as_p0)),
        "visible_as_p1_avg_payoff": float(np.mean(visible_as_p1)),
        "knowledge_as_p0_avg_payoff": float(np.mean(knowledge_as_p0)),
        "knowledge_as_p1_avg_payoff": float(np.mean(knowledge_as_p1)),

        "visible_winrate": float(np.mean(np.asarray(visible_payoffs) > 0.0)),
        "knowledge_winrate": float(np.mean(np.asarray(knowledge_payoffs) > 0.0)),

        **visible_policy_log,
        **knowledge_policy_log,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--visible-ckpt",
        "--flat-ckpt",
        dest="visible_ckpt",
        type=str,
        required=True,
        help="Checkpoint trained with visible observations.",
    )
    parser.add_argument(
        "--knowledge-ckpt",
        "--structured-ckpt",
        dest="knowledge_ckpt",
        type=str,
        required=True,
        help="Checkpoint trained with knowledge observations.",
    )
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    result = evaluate(
        visible_ckpt=args.visible_ckpt,
        knowledge_ckpt=args.knowledge_ckpt,
        num_matches=args.matches,
        base_seed=args.seed,
        deterministic=args.deterministic,
        device=args.device,
    )

    print("\n=== Visible vs Knowledge Evaluation ===")
    for k, v in result.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")

if __name__ == "__main__":
    main()
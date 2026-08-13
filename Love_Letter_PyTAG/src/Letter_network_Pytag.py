from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import copy
import random
import torch
import torch.nn as nn
from torch.optim import Adam

from Letter_env_Pytag import PyTAGLetterEnv
from cli import parse_args

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.mlp = MLP(obs_dim, act_dim, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)

class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.mlp = MLP(obs_dim, 1, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs).squeeze(-1)

def _get_legal_actions(env: PyTAGLetterEnv, player_id: int) -> List[int]:
    legal_actions = env.get_raw_legal_actions()
    if not legal_actions and player_id == env.current_player:
        legal_actions = list(env.raw_legal_actions)
    return list(legal_actions)

@torch.no_grad()
def select_action(env: PyTAGLetterEnv, observation: torch.Tensor, player_id: int, actor: nn.Module, deterministic: bool = False,) -> Tuple[int, float, List[int]]:
    """
    Return:
        action_idx: int
        logp: float (in the legal sub-distribution)
        legal_actions: List[int]
    """

    # legal actions
    legal_actions = _get_legal_actions(env, player_id)

    if len(legal_actions) == 0:
        raise RuntimeError(f"No legal actions for player {player_id}.")

    obs_t = observation.view(-1) if observation.dim() != 1 else observation
    logits = actor(obs_t)
    logits = logits.view(-1) if logits.dim() != 1 else logits

    # Only take legal actions for Softmax (become Policy probability)
    legal_idx = torch.tensor(legal_actions, dtype=torch.long, device=logits.device)
    legal_logits = logits.index_select(0, legal_idx)
    dist = torch.distributions.Categorical(logits=legal_logits)

    # Probability: Max or Sample
    if deterministic:
        k = int(torch.argmax(legal_logits).item())
    else:
        k = int(dist.sample().item())

    action_idx = int(legal_actions[k])
    logp = float(dist.log_prob(torch.tensor(k, device=logits.device)).item())
    return action_idx, logp, legal_actions

def logp_entropy_with_legal(actor: nn.Module, obs_b: torch.Tensor, act_b: torch.Tensor, legal_list: List[List[int]],) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute:
    - logp_new: [B] (The log prob of the action in the legal sub-distribution)
    - entropy:  [B] (The entropy of the legal sub-distribution)
    """
    batch_size = obs_b.shape[0]
    logits_b = actor(obs_b)
    logp_new = torch.empty(batch_size, device=obs_b.device, dtype=torch.float32)
    entropy = torch.empty(batch_size, device=obs_b.device, dtype=torch.float32)

    for i in range(batch_size):
        legal_actions = legal_list[i]
        legal_idx = torch.tensor(legal_actions, dtype=torch.long, device=obs_b.device)
        legal_logits = logits_b[i].index_select(0, legal_idx)
        dist = torch.distributions.Categorical(logits=legal_logits)
        
        # the act record in batch
        a = int(act_b[i].item())

        # the k-th legal action
        k = legal_actions.index(a)

        logp_new[i] = dist.log_prob(torch.tensor(k, device=obs_b.device))
        entropy[i] = dist.entropy()

    return logp_new, entropy

def compute_gae_flat(rewards: torch.Tensor,values: torch.Tensor,dones: torch.Tensor,gamma: float,lam: float,) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE for one chronological trajectory."""
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)

    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)

    for t in reversed(range(T)):
        if t == T - 1:
            next_value = torch.zeros((), dtype=values.dtype, device=values.device)
        else:
            next_value = values[t + 1]

        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns

@dataclass
class PPOConfig:
    target_steps_per_update: int = 4000

    # PPO
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    minibatch_size: int = 500

    # loss weights
    ent_coef: float = 0.005
    vf_coef: float = 0.5

    # optim
    actor_lr: float = 9e-4
    critic_lr: float = 1e-3
    max_grad_norm: float = 0.5

    # reward
    round_win_reward: float = 0.0
    match_win_reward: float = 1.0
    match_lose_reward: float = -1.0

class PPOTrainer:
    def __init__(self, env: PyTAGLetterEnv, actor: Actor, critic: Critic, cfg: PPOConfig, device: Optional[str] = None,):
        self.env = env
        self.actor = actor
        self.critic = critic
        self.cfg = cfg

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.actor.to(self.device)
        self.critic.to(self.device)

        self.actor_optim = Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.checkpoint_pool = []
        self.newest_opponent_actor: Optional[nn.Module] = None
        self.opponent_policies = self._sample_opponent_policies()
        self.current_learner_step = 0
        self.current_env_step = 0
        self.checkpoint_number = 100_000
        self.need_to_change_opponent_policies = 20_000
        self.count_to_vs_java_policy = 20_000

    def _clone_frozen_actor(self, actor: nn.Module) -> nn.Module:
        cloned = copy.deepcopy(actor)
        cloned.to(self.device)
        cloned.eval()
        for p in cloned.parameters():
            p.requires_grad_(False)
        return cloned

    def _init_opponent_pool_if_needed(self) -> None:
        '''init checkpoint_pool and newest_opponent_actor'''
        if len(self.checkpoint_pool) == 0:
            self.checkpoint_pool.append(self._clone_frozen_actor(self.actor))
            self.newest_opponent_actor = self.checkpoint_pool[-1]

    def _add_opponent_to_pool(self) -> None:
        '''Add the current actor to the checkpoint_pool (frozen) and keep at most 10 opponents'''
        self.checkpoint_pool.append(self._clone_frozen_actor(self.actor))
        if len(self.checkpoint_pool) > 10:
            self.checkpoint_pool.pop(0)

    def _sample_opponent_policies(self) -> List[nn.Module]:
        '''from checkpoint_pool sample opponents (50% chance to sample the newest opponent, 50% chance to sample an older opponent)'''
        self._init_opponent_pool_if_needed()
        pool = list(self.checkpoint_pool)
        self.newest_opponent_actor = pool[-1]
        opponent_policies = []

        for pid in range(self.env.n_players):
            if self.env._rng.random() < 0.5:
                opponent_policies.append(self.newest_opponent_actor)
            else:
                opponent_policies.append(self.env._rng.choice(pool[:-1]) if len(pool) > 1 else self.newest_opponent_actor)

        return opponent_policies
    
    @torch.no_grad()
    def _play_one_match_vs_java_policy(self,opponent: str,learner_seat: int,seed: int,deterministic: bool = True,) -> Dict[str, Any]:
        '''evaluate the current actor against a Java baseline policy (random, osla, mcts) for one match'''
        if opponent not in {"random", "osla", "mcts"}:
            raise ValueError(f"Unsupported Java baseline: {opponent}")

        agent_ids = [opponent] * self.env.n_players
        agent_ids[learner_seat] = "python"

        eval_env = PyTAGLetterEnv(
            n_players=self.env.n_players,
            seed=seed,
            verbose=False,
            agent_ids=agent_ids,
        )

        try:
            eval_env.reset()

            while not eval_env.done:
                # mixed agent mode, PyTAG only exposes the current python seat
                if eval_env.current_player != learner_seat:
                    raise RuntimeError(f"Expected python learner seat {learner_seat}, "f"but got current_player={eval_env.current_player}.")

                obs_np = eval_env.get_observation(player_id=learner_seat)
                obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

                action_idx, _, _ = select_action(
                    env=eval_env,
                    observation=obs_t,
                    player_id=learner_seat,
                    actor=self.actor,
                    deterministic=deterministic,
                )

                done, info = eval_env.step_java(action_idx)

            winner = int(eval_env.game_winner)
            return {
                "winner": winner,
                "learner_seat": learner_seat,
                "learner_win": int(winner == learner_seat),
                "learner_score": info["final score"][learner_seat],
                "score_diff": info["final score"][learner_seat] - max(info["final score"]),
            }

        finally:
            eval_env.close()

    @torch.no_grad()
    def evaluate_vs_java_policy(self,opponent: str,episodes: int = 50,base_seed: Optional[int] = None,deterministic: bool = True,) -> Dict[str, Any]:
        '''evaluate the current actor against a Java baseline policy (random, osla, mcts) for matches'''
        if opponent not in {"random", "osla", "mcts"}:
            raise ValueError(f"Unsupported Java baseline: {opponent}")

        if base_seed is None:
            base_seed = int(self.env.seed)

        n_players = self.env.n_players
        learner_wins = 0
        seat_games = [0] * n_players
        seat_wins = [0] * n_players
        winners = [0] * n_players

        learner_mean_score = 0
        learner_mean_score_diff = 0

        for ep in range(episodes):
            learner_seat = ep % n_players
            seat_games[learner_seat] += 1

            result = self._play_one_match_vs_java_policy(
                opponent=opponent,
                learner_seat=learner_seat,
                seed=base_seed + ep,
                deterministic=deterministic,
            )

            winner = int(result["winner"])
            winners[winner] += 1

            if result["learner_win"]:
                learner_wins += 1
                seat_wins[learner_seat] += 1

            learner_mean_score += result["learner_score"]
            learner_mean_score_diff += result["score_diff"]

        learner_win_rate = learner_wins / max(1, episodes)
        per_seat_win_rate = [
            seat_wins[s] / seat_games[s] if seat_games[s] > 0 else None
            for s in range(n_players)
        ]

        learner_mean_score /= max(1, episodes)
        learner_mean_score_diff /= max(1, episodes)

        return {
            "opponent": opponent,
            "episodes": episodes,
            "learner_wins": learner_wins,
            "learner_win_rate": learner_win_rate,
            "seat_games": seat_games,
            "seat_wins": seat_wins,
            "seat_win_rate": per_seat_win_rate,
            "winner_hist": winners,
            "base_seed": int(base_seed),
            "learner_mean_score": learner_mean_score,
            "learner_mean_score_diff": learner_mean_score_diff,
        }
    
    def collect_steps(self) -> Dict[str, Any]:
        cfg = self.cfg
        env = self.env

        self._init_opponent_pool_if_needed()

        players_win_round_count = [0] * env.n_players
        players_win_epoch_count = [0] * env.n_players
        total_rounds = 0
        all_drawn_count = 0

        if getattr(env, "done", False):
            env.reset()

        buffer_obs: List[np.ndarray] = []
        buffer_act: List[int] = []
        buffer_logp: List[float] = []
        buffer_value: List[float] = []
        buffer_reward: List[float] = []
        buffer_done: List[float] = []
        buffer_legal: List[List[int]] = []

        learner_steps = 0
        learner_seat = env._rng.choice(range(env.n_players))
        last_idx = -1
        
        while learner_steps < cfg.target_steps_per_update or not env.done:
            pid = env.current_player

            obs_np = env.get_observation(player_id=pid)
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

            with torch.inference_mode():
                if pid == learner_seat:
                    value = float(self.critic(obs_t).item())
                    action_idx, logp, legal_actions = select_action(
                        env=env, observation=obs_t, player_id=pid, actor=self.actor, deterministic=False
                    )
                else:
                    opp_actor = self.opponent_policies[pid]
                    action_idx, _, legal_actions = select_action(
                        env=env, observation=obs_t, player_id=pid, actor=opp_actor, deterministic=False
                    )
                    value, logp = 0.0, 0.0

            done, info = env.step(action_idx)

            if pid == learner_seat:
                buffer_obs.append(obs_np)
                buffer_act.append(int(action_idx))
                buffer_logp.append(float(logp))
                buffer_value.append(float(value))
                buffer_reward.append(0.0)
                buffer_done.append(float(done))
                buffer_legal.append(legal_actions)

                last_idx = len(buffer_reward) - 1
                learner_steps += 1

                # learner add 1 step
                self.current_learner_step += 1
            
            # env add 1 step
            self.current_env_step += 1

            winners = info.get("round winners", None)
            if winners is not None and last_idx != -1:

                # for statistics
                total_rounds += 1
                if bool(info.get("all card drawn", False)):
                    all_drawn_count += 1
                for w in winners:
                    players_win_round_count[int(w)] += 1

                if done and env.game_winner is not None:
                    # for statistics
                    players_win_epoch_count[int(env.game_winner)] += 1

                    if last_idx != -1:

                        # put reward and done for the last step of the learner
                        buffer_reward[last_idx] += (cfg.match_win_reward if learner_seat == env.game_winner else cfg.match_lose_reward)
                        buffer_done[last_idx] = 1.0

            # If the game is over but we haven't collected enough learner steps, continue to the next round (switch seats)
            if env.done:

                # Every 20,000 env steps, change the opponent (sample from checkpoint_pool)
                if self.current_env_step >= self.need_to_change_opponent_policies:
                    self.opponent_policies = self._sample_opponent_policies()
                    self.need_to_change_opponent_policies += 20_000

                # If the game is over but we haven't collected enough learner steps, continue to the next round (switch seats)
                if learner_steps < cfg.target_steps_per_update:
                    env.reset()
                    learner_seat = env._rng.choice(range(env.n_players))
                    last_idx = -1

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),
            "act": np.array(buffer_act, dtype=np.int64),
            "logp": np.array(buffer_logp, dtype=np.float32),
            "val": np.array(buffer_value, dtype=np.float32),
            "rew": np.array(buffer_reward, dtype=np.float32),
            "done": np.array(buffer_done, dtype=np.float32),
            "legal": buffer_legal,
            "players_win_round_count": players_win_round_count,
            "players_win_epoch_count": players_win_epoch_count,
            "total_rounds": total_rounds,
            "all_drawn_count": all_drawn_count,
            "learner_steps": learner_steps
        }

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        cfg = self.cfg

        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(batch["act"], dtype=torch.long, device=self.device)
        logp_old = torch.as_tensor(batch["logp"], dtype=torch.float32, device=self.device)
        val_old = torch.as_tensor(batch["val"], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(batch["rew"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(batch["done"], dtype=torch.float32, device=self.device)
        legal_list: List[List[int]] = batch["legal"]

        adv, ret = compute_gae_flat(rewards=rew, values=val_old, dones=done, gamma=cfg.gamma, lam=cfg.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        T = obs.shape[0]
        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        n_mb = 0

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(T, device=self.device)
            for start in range(0, T, cfg.minibatch_size):
                mb = perm[start:start + cfg.minibatch_size]
                if mb.numel() == 0:
                    continue

                mb_obs = obs[mb]
                mb_act = act[mb]
                mb_adv = adv[mb]
                mb_ret = ret[mb]
                mb_val_old = val_old[mb]
                mb_legal = [legal_list[i] for i in mb.tolist()]
                mb_logp_old = logp_old[mb]

                logp_new, ent = logp_entropy_with_legal(self.actor, mb_obs, mb_act, mb_legal)
                ratio = torch.exp(logp_new - mb_logp_old)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value = self.critic(mb_obs).view(-1)
                value_clipped = mb_val_old + torch.clamp(value - mb_val_old, -cfg.clip_eps, cfg.clip_eps)
                v_loss_unclipped = (value - mb_ret) ** 2
                v_loss_clipped = (value_clipped - mb_ret) ** 2
                value_loss = torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy = ent.mean()
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                self.actor_optim.zero_grad()
                self.critic_optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    cfg.max_grad_norm,
                )
                self.actor_optim.step()
                self.critic_optim.step()

                with torch.no_grad():
                    approx_kl = (mb_logp_old - logp_new).mean()
                    clip_frac = (torch.abs(ratio - 1.0) > cfg.clip_eps).float().mean()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.item())
                metrics["approx_kl"] += float(approx_kl.item())
                metrics["clip_frac"] += float(clip_frac.item())
                n_mb += 1

        if n_mb > 0:
            for k in metrics:
                metrics[k] /= n_mb

        return metrics

    def train(self, log_every: int = 10, target_name: str = "pytag_ppo", file_name: Optional[str] = None,) -> None:
        file_name = file_name or "."
        os.makedirs(file_name, exist_ok=True)

        checkpoint_cnt = 0
        episodes_per_opponent = 50
        deterministic = True
        upd = 0

        while checkpoint_cnt < 10:
            batch = self.collect_steps()
            metrics = self.update(batch)
            if self.current_learner_step >= self.count_to_vs_java_policy:
                eval_step = int(self.count_to_vs_java_policy)
                stats = {
                    "learner_step": eval_step,
                    "random": self.evaluate_vs_java_policy(
                        opponent="random",
                        episodes=episodes_per_opponent,
                        base_seed=self.env.seed + eval_step + 0,
                        deterministic=deterministic,
                    ),
                    "osla": self.evaluate_vs_java_policy(
                        opponent="osla",
                        episodes=episodes_per_opponent,
                        base_seed=self.env.seed + eval_step + 10_000,
                        deterministic=deterministic,
                    ),
                    "mcts": self.evaluate_vs_java_policy(
                        opponent="mcts",
                        episodes=episodes_per_opponent,
                        base_seed=self.env.seed + eval_step + 20_000,
                        deterministic=deterministic,
                    ),
                }

                stats["random_winrate"] = stats["random"]["learner_win_rate"]
                stats["osla_winrate"] = stats["osla"]["learner_win_rate"]
                stats["mcts_winrate"] = stats["mcts"]["learner_win_rate"]

                print(
                    f"[java-baseline eval @ learner_step={eval_step}] "
                    f"random={stats['random_winrate']:.4f} "
                    f"osla={stats['osla_winrate']:.4f} "
                    f"mcts={stats['mcts_winrate']:.4f}"
                )

                if file_name is not None:
                    os.makedirs(file_name, exist_ok=True)
                    eval_json_path = os.path.join(file_name, f"{target_name}_java_baseline_eval_{self.env.seed}.json")

                    if os.path.exists(eval_json_path):
                        with open(eval_json_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                    else:
                        data = []

                    data.append(stats)

                    with open(eval_json_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2)
                self.count_to_vs_java_policy += 20_000

            # Every 100_000 learner steps, save a checkpoint (regardless of whether the update count is reached), and keep at most 10 opponents
            if self.current_learner_step >= self.checkpoint_number:

                # Add the current actor to the checkpoint_pool (frozen) and keep at most 10 opponents
                self._add_opponent_to_pool()

                save_path = os.path.join(file_name, f"{target_name}_seed{self.env.seed}_checkpoint{self.current_learner_step}.pt")
                self.save(save_path)
                self.checkpoint_number += 100_000
                checkpoint_cnt += 1
                print(f"Saved checkpoint at learner steps {self.current_learner_step} -> {save_path}")

            if log_every and (upd % log_every == 0):
                print(
                    f"[updates {upd}] "
                    f"policy_loss={metrics['policy_loss']:.4f} "
                    f"value_loss={metrics['value_loss']:.4f} "
                    f"entropy={metrics['entropy']:.4f} "
                    f"kl={metrics['approx_kl']:.6f}"
                )

            total_epoch = max(1, sum(batch["players_win_epoch_count"]))

            stats = {
                "updates": upd,
                "policy_loss": metrics["policy_loss"],
                "value_loss": metrics["value_loss"],
                "entropy": metrics["entropy"],
                "approx_kl": metrics["approx_kl"],
                **{
                    f"player{i}_winrate(epoch)": round(batch["players_win_epoch_count"][i] / total_epoch, 4)
                    for i in range(self.env.n_players)
                },
                **{
                    f"player{i}_winrate(round)": round(batch["players_win_round_count"][i] / max(1, batch["total_rounds"]), 4)
                    for i in range(self.env.n_players)
                },
                "drawn_all_rate": round(batch["all_drawn_count"] / max(1, batch["total_rounds"]), 4),
            }

            save_json_path = os.path.join(file_name, f"{target_name}_training_stats_{self.env.seed}.json")
            if os.path.exists(save_json_path):
                with open(save_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = []
            data.append(stats)
            with open(save_json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            upd += 1

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optim_state_dict": self.actor_optim.state_dict(),
                "critic_optim_state_dict": self.critic_optim.state_dict(),
                "cfg": vars(self.cfg),
            },
            path,
        )

    def load(self, path: str, strict: bool = True) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=strict)
        self.critic.load_state_dict(ckpt["critic_state_dict"], strict=strict)
        if "actor_optim_state_dict" in ckpt:
            self.actor_optim.load_state_dict(ckpt["actor_optim_state_dict"])
        if "critic_optim_state_dict" in ckpt:
            self.critic_optim.load_state_dict(ckpt["critic_optim_state_dict"])

def run_train_main() -> None:
    args = parse_args()
    env = PyTAGLetterEnv(n_players=args.n_players, seed=args.seed, verbose=False)
    print(f"Initialized PyTAG environment with seed={env.seed} and n_players={env.n_players}")

    random.seed(env.seed)
    np.random.seed(env.seed)
    torch.manual_seed(env.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(env.seed)
        torch.cuda.manual_seed_all(env.seed)

    steps = args.steps
    epochs = args.epochs
    minibatch = args.minibatch

    cfg = PPOConfig(
        target_steps_per_update=steps,
        ppo_epochs=epochs,
        minibatch_size=minibatch,
    )

    actor = Actor(env.observation_space, env.action_space, hidden=(256, 256))
    critic = Critic(env.observation_space, hidden=(256, 256))
    trainer = PPOTrainer(env=env, actor=actor, critic=critic, cfg=cfg, device=args.device)

    out_dir = f"pytag_{args.n_players}p_models"
    start = time.time()
    trainer.train(
        log_every=args.log_every,
        target_name="pytag_ppo",
        file_name=out_dir,
    )

    if args.save:
        trainer.save(args.save)
        print(f"Saved final checkpoint -> {args.save}")

    env.close()
    print(f"Training finished in {time.time() - start:.2f} seconds")

if __name__ == "__main__":
    for i in range(1):
        run_train_main()

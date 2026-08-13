from __future__ import annotations

import copy
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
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
def select_action(env: PyTAGLetterEnv,observation: torch.Tensor,player_id: int,actor: nn.Module,deterministic: bool = False,) -> Tuple[int, float, List[int]]:
    """
    Return:
      action_idx: int
      logp: float (in the legal sub-distribution)
      legal_actions: List[int]
    """
    legal_actions = _get_legal_actions(env, player_id)
    if len(legal_actions) == 0:
        raise RuntimeError(f"No legal actions for player {player_id}.")

    obs_t = observation.view(-1) if observation.dim() != 1 else observation
    logits = actor(obs_t)
    logits = logits.view(-1) if logits.dim() != 1 else logits

    legal_idx = torch.tensor(legal_actions, dtype=torch.long, device=logits.device)
    legal_logits = logits.index_select(0, legal_idx)
    dist = torch.distributions.Categorical(logits=legal_logits)

    if deterministic:
        k = int(torch.argmax(legal_logits).item())
    else:
        k = int(dist.sample().item())

    action_idx = int(legal_actions[k])
    logp = float(dist.log_prob(torch.tensor(k, device=logits.device)).item())
    return action_idx, logp, legal_actions

def logp_entropy_with_legal(actor: nn.Module,obs_b: torch.Tensor,act_b: torch.Tensor,legal_list: List[List[int]],) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size = obs_b.shape[0]
    logits_b = actor(obs_b)
    logp_new = torch.empty(batch_size, device=obs_b.device, dtype=torch.float32)
    entropy = torch.empty(batch_size, device=obs_b.device, dtype=torch.float32)

    for i in range(batch_size):
        legal_actions = legal_list[i]
        legal_idx = torch.tensor(legal_actions, dtype=torch.long, device=obs_b.device)
        legal_logits = logits_b[i].index_select(0, legal_idx)
        dist = torch.distributions.Categorical(logits=legal_logits)

        a = int(act_b[i].item())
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

def compute_gae_by_player(rewards: torch.Tensor,values: torch.Tensor,dones: torch.Tensor,player_ids: torch.Tensor,gamma: float,lam: float,) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE separately for each player's chronological trajectory."""
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)

    for pid in torch.unique(player_ids):
        indices = torch.where(player_ids == pid)[0]

        player_advantages, player_returns = compute_gae_flat(
            rewards=rewards[indices],
            values=values[indices],
            dones=dones[indices],
            gamma=gamma,
            lam=lam,
        )

        advantages[indices] = player_advantages
        returns[indices] = player_returns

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
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    max_grad_norm: float = 0.5

    # reward
    round_win_reward: float = 0.05
    match_win_reward: float = 1.0
    match_lose_reward: float = -1.0

    # custom self-play scheduler
    shared_total_steps: int = 1_000_000
    shared_warmup_steps: int = 100_000
    shared_block_steps: int = 100_000
    eval_every_shared_steps: int = 20_000
    br_init_steps: int = 100_000
    br_extra_steps: int = 40_000
    gap_matches: int = 200
    gap_threshold: float = 0.1
    max_br_extensions: int = 10
    save_every_shared_steps: int = 100_000

class PPOTrainer:
    def __init__(
        self,
        env: PyTAGLetterEnv,
        actor: Actor,
        critic: Critic,
        cfg: PPOConfig,
        device: Optional[str] = None,
        actor_hidden: Sequence[int] = (256, 256),
        critic_hidden: Sequence[int] = (256, 256),
    ):
        self.env = env
        self.actor = actor
        self.critic = critic
        self.cfg = cfg
        self.actor_hidden = tuple(actor_hidden)
        self.critic_hidden = tuple(critic_hidden)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.actor.to(self.device)
        self.critic.to(self.device)

        self.actor_optim = Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.current_shared_learner_step = 0
        self.current_env_step = 0
        self.next_eval_shared_step = cfg.eval_every_shared_steps
        self.next_shared_checkpoint_step = cfg.save_every_shared_steps

    # -------------------------------------------------
    # generic helpers
    # -------------------------------------------------
    def _clone_frozen_actor(self, actor: nn.Module) -> nn.Module:
        cloned = copy.deepcopy(actor)
        cloned.to(self.device)
        cloned.eval()
        for p in cloned.parameters():
            p.requires_grad_(False)
        return cloned

    def _make_fresh_trainer(self) -> "PPOTrainer":
        actor = Actor(self.env.observation_space, self.env.action_space, hidden=self.actor_hidden)
        critic = Critic(self.env.observation_space, hidden=self.critic_hidden)
        return PPOTrainer(
            env=self.env,
            actor=actor,
            critic=critic,
            cfg=self.cfg,
            device=str(self.device),
            actor_hidden=self.actor_hidden,
            critic_hidden=self.critic_hidden,
        )

    @staticmethod
    def _new_stats_dict(n_players: int) -> Dict[str, Any]:
        return {
            "players_win_round_count": [0] * n_players,
            "players_win_epoch_count": [0] * n_players,
            "total_rounds": 0,
            "all_drawn_count": 0,
        }

    # -------------------------------------------------
    # evaluation vs java baselines
    # -------------------------------------------------
    @torch.no_grad()
    def _play_one_match_vs_java_policy(self,opponent: str,learner_seat: int,seed: int,deterministic: bool = True,) -> Dict[str, Any]:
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
                if eval_env.current_player != learner_seat:
                    raise RuntimeError(
                        f"Expected python learner seat {learner_seat}, but got current_player={eval_env.current_player}."
                    )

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
        if opponent not in {"random", "osla", "mcts"}:
            raise ValueError(f"Unsupported Java baseline: {opponent}")

        if base_seed is None:
            base_seed = int(self.env.seed)

        n_players = self.env.n_players
        learner_wins = 0
        seat_games = [0] * n_players
        seat_wins = [0] * n_players
        winners = [0] * n_players

        learner_mean_score = 0.0
        learner_mean_score_diff = 0.0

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

    # -------------------------------------------------
    # collectors for the three modes
    # -------------------------------------------------
    def collect_shared_steps(self, target_steps: int) -> Dict[str, Any]:
        cfg = self.cfg
        env = self.env
        stats = self._new_stats_dict(env.n_players)

        if getattr(env, "done", False):
            env.reset()

        buffer_obs: List[np.ndarray] = []
        buffer_act: List[int] = []
        buffer_logp: List[float] = []
        buffer_value: List[float] = []
        buffer_reward: List[float] = []
        buffer_done: List[float] = []
        buffer_legal: List[List[int]] = []
        buffer_pid: List[int] = []
        last_idx: List[int] = [-1] * env.n_players

        shared_steps = 0
        while shared_steps < target_steps or not env.done:
            pid = env.current_player
            obs_np = env.get_observation(player_id=pid)
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

            with torch.inference_mode():
                value = float(self.critic(obs_t).item())
                action_idx, logp, legal_actions = select_action(
                    env=env,
                    observation=obs_t,
                    player_id=pid,
                    actor=self.actor,
                    deterministic=False,
                )

            done, info = env.step(action_idx)
            self.current_env_step += 1

            buffer_obs.append(obs_np)
            buffer_act.append(int(action_idx))
            buffer_logp.append(float(logp))
            buffer_value.append(float(value))
            buffer_reward.append(0.0)
            buffer_done.append(float(done))
            buffer_legal.append(legal_actions)
            buffer_pid.append(int(pid))

            last_idx[pid] = len(buffer_reward) - 1
            shared_steps += 1
            self.current_shared_learner_step += 1

            winners = info.get("round winners", None)
            if winners is not None:
                stats["total_rounds"] += 1
                if bool(info.get("all card drawn", False)):
                    stats["all_drawn_count"] += 1
                for w in winners:
                    w = int(w)
                    stats["players_win_round_count"][w] += 1
                    j = last_idx[w]
                    if j != -1:
                        buffer_reward[j] += cfg.round_win_reward

                if done and env.game_winner is not None:
                    winner = int(env.game_winner)
                    stats["players_win_epoch_count"][winner] += 1
                    for p in range(env.n_players):
                        j = last_idx[p]
                        if j != -1:
                            buffer_reward[j] += cfg.match_win_reward if p == winner else cfg.match_lose_reward
                            buffer_done[j] = 1.0

            if env.done and shared_steps < target_steps:
                env.reset()
                last_idx = [-1] * env.n_players

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),
            "act": np.array(buffer_act, dtype=np.int64),
            "logp": np.array(buffer_logp, dtype=np.float32),
            "val": np.array(buffer_value, dtype=np.float32),
            "rew": np.array(buffer_reward, dtype=np.float32),
            "done": np.array(buffer_done, dtype=np.float32),
            "legal": buffer_legal,
            "pid": np.array(buffer_pid, dtype=np.int64),
            "players_win_round_count": stats["players_win_round_count"],
            "players_win_epoch_count": stats["players_win_epoch_count"],
            "total_rounds": stats["total_rounds"],
            "all_drawn_count": stats["all_drawn_count"],
            "learner_steps": shared_steps,
            "mode": "all_shared",
        }

    def collect_br_steps(self, train_seat: int, opponent_actor: nn.Module, target_steps: int) -> Dict[str, Any]:
        cfg = self.cfg
        env = self.env
        opponent_actor.eval()

        if getattr(env, "done", False):
            env.reset()

        buffer_obs: List[np.ndarray] = []
        buffer_act: List[int] = []
        buffer_logp: List[float] = []
        buffer_value: List[float] = []
        buffer_reward: List[float] = []
        buffer_done: List[float] = []
        buffer_legal: List[List[int]] = []

        last_idx = -1
        learner_steps = 0
        train_win_rounds = 0
        train_win_epochs = 0
        total_rounds = 0
        all_drawn_count = 0

        while learner_steps < target_steps or not env.done:
            pid = env.current_player
            obs_np = env.get_observation(player_id=pid)
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

            with torch.inference_mode():
                if pid == train_seat:
                    value = float(self.critic(obs_t).item())
                    action_idx, logp, legal_actions = select_action(
                        env=env,
                        observation=obs_t,
                        player_id=pid,
                        actor=self.actor,
                        deterministic=False,
                    )
                else:
                    action_idx, _, legal_actions = select_action(
                        env=env,
                        observation=obs_t,
                        player_id=pid,
                        actor=opponent_actor,
                        deterministic=False,
                    )
                    value, logp = 0.0, 0.0

            done, info = env.step(action_idx)
            self.current_env_step += 1

            if pid == train_seat:
                buffer_obs.append(obs_np)
                buffer_act.append(int(action_idx))
                buffer_logp.append(float(logp))
                buffer_value.append(float(value))
                buffer_reward.append(0.0)
                buffer_done.append(float(done))
                buffer_legal.append(legal_actions)

                last_idx = len(buffer_reward) - 1
                learner_steps += 1

            winners = info.get("round winners", None)
            if winners is not None and last_idx != -1:
                total_rounds += 1
                if bool(info.get("all card drawn", False)):
                    all_drawn_count += 1
                if train_seat in winners:
                    buffer_reward[last_idx] += cfg.round_win_reward
                    train_win_rounds += 1

                if done and env.game_winner is not None:
                    winner = int(env.game_winner)
                    buffer_reward[last_idx] += cfg.match_win_reward if winner == train_seat else cfg.match_lose_reward
                    buffer_done[last_idx] = 1.0
                    if winner == train_seat:
                        train_win_epochs += 1

            if env.done and learner_steps < target_steps:
                env.reset()
                last_idx = -1

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),
            "act": np.array(buffer_act, dtype=np.int64),
            "logp": np.array(buffer_logp, dtype=np.float32),
            "val": np.array(buffer_value, dtype=np.float32),
            "rew": np.array(buffer_reward, dtype=np.float32),
            "done": np.array(buffer_done, dtype=np.float32),
            "legal": buffer_legal,
            "learner_steps": learner_steps,
            "train_win_rounds": train_win_rounds,
            "train_win_epochs": train_win_epochs,
            "total_rounds": total_rounds,
            "all_drawn_count": all_drawn_count,
            "mode": f"br_seat_{train_seat}",
        }

    def collect_shared_vs_br_steps(self, br_pool: Dict[int, nn.Module], target_steps: int) -> Dict[str, Any]:
        cfg = self.cfg
        env = self.env
        stats = self._new_stats_dict(env.n_players)

        if getattr(env, "done", False):
            env.reset()

        for seat in br_pool:
            br_pool[seat].eval()

        buffer_obs: List[np.ndarray] = []
        buffer_act: List[int] = []
        buffer_logp: List[float] = []
        buffer_value: List[float] = []
        buffer_reward: List[float] = []
        buffer_done: List[float] = []
        buffer_legal: List[List[int]] = []
        buffer_pid: List[int] = []
        last_idx = [-1] * env.n_players

        shared_steps = 0
        mode_choices: List[Optional[int]] = [None] + list(range(env.n_players))
        br_seat: Optional[int] = int(env._rng.choice(mode_choices[1:])) if False else None
        current_mode_label = "all_shared"

        def sample_match_mode() -> Optional[int]:
            choice = env._rng.choice(mode_choices)
            return None if choice is None else int(choice)

        br_seat = sample_match_mode()
        current_mode_label = "all_shared" if br_seat is None else f"br_seat_{br_seat}"

        while shared_steps < target_steps or not env.done:
            pid = env.current_player
            obs_np = env.get_observation(player_id=pid)
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

            use_shared = br_seat is None or pid != br_seat
            with torch.inference_mode():
                if use_shared:
                    value = float(self.critic(obs_t).item())
                    action_idx, logp, legal_actions = select_action(
                        env=env,
                        observation=obs_t,
                        player_id=pid,
                        actor=self.actor,
                        deterministic=False,
                    )
                else:
                    action_idx, _, legal_actions = select_action(
                        env=env,
                        observation=obs_t,
                        player_id=pid,
                        actor=br_pool[br_seat],
                        deterministic=False,
                    )
                    value, logp = 0.0, 0.0

            done, info = env.step(action_idx)
            self.current_env_step += 1

            if use_shared:
                buffer_obs.append(obs_np)
                buffer_act.append(int(action_idx))
                buffer_logp.append(float(logp))
                buffer_value.append(float(value))
                buffer_reward.append(0.0)
                buffer_done.append(float(done))
                buffer_legal.append(legal_actions)
                buffer_pid.append(int(pid))
                last_idx[pid] = len(buffer_reward) - 1
                shared_steps += 1
                self.current_shared_learner_step += 1

            winners = info.get("round winners", None)
            if winners is not None:
                stats["total_rounds"] += 1
                if bool(info.get("all card drawn", False)):
                    stats["all_drawn_count"] += 1

                for w in winners:
                    w = int(w)
                    if br_seat is not None and w == br_seat:
                        continue
                    stats["players_win_round_count"][w] += 1
                    j = last_idx[w]
                    if j != -1:
                        buffer_reward[j] += cfg.round_win_reward

                if done and env.game_winner is not None:
                    winner = int(env.game_winner)
                    if not (br_seat is not None and winner == br_seat):
                        stats["players_win_epoch_count"][winner] += 1
                    for p in range(env.n_players):
                        if br_seat is not None and p == br_seat:
                            continue
                        j = last_idx[p]
                        if j != -1:
                            buffer_reward[j] += cfg.match_win_reward if p == winner else cfg.match_lose_reward
                            buffer_done[j] = 1.0

            if env.done and shared_steps < target_steps:
                env.reset()
                last_idx = [-1] * env.n_players
                br_seat = sample_match_mode()
                current_mode_label = "all_shared" if br_seat is None else f"br_seat_{br_seat}"

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),
            "act": np.array(buffer_act, dtype=np.int64),
            "logp": np.array(buffer_logp, dtype=np.float32),
            "val": np.array(buffer_value, dtype=np.float32),
            "rew": np.array(buffer_reward, dtype=np.float32),
            "done": np.array(buffer_done, dtype=np.float32),
            "legal": buffer_legal,
            "pid": np.array(buffer_pid, dtype=np.int64),
            "players_win_round_count": stats["players_win_round_count"],
            "players_win_epoch_count": stats["players_win_epoch_count"],
            "total_rounds": stats["total_rounds"],
            "all_drawn_count": stats["all_drawn_count"],
            "learner_steps": shared_steps,
            "mode": current_mode_label,
        }

    # -------------------------------------------------
    # gap evaluation
    # -------------------------------------------------
    @torch.no_grad()
    def _run_one_match(self, actors_by_seat: List[nn.Module], seed: int, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        eval_env = PyTAGLetterEnv(n_players=self.env.n_players, seed=seed, verbose=False)
        try:
            eval_env.reset()
            u_train = np.zeros(eval_env.n_players, dtype=np.float32)

            while not eval_env.done:
                pid = eval_env.current_player
                obs_np = eval_env.get_observation(player_id=pid)
                obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
                action_idx, _, _ = select_action(
                    env=eval_env,
                    observation=obs_t,
                    player_id=pid,
                    actor=actors_by_seat[pid],
                    deterministic=deterministic,
                )
                done, info = eval_env.step(action_idx)

                winners = info.get("round winners", None)
                if winners is not None:
                    for w in winners:
                        u_train[int(w)] += cfg.round_win_reward

                if done:
                    winner = int(eval_env.game_winner)
                    for p in range(eval_env.n_players):
                        u_train[p] += cfg.match_win_reward if p == winner else cfg.match_lose_reward
                    break

            u_win = np.zeros(eval_env.n_players, dtype=np.float32)
            u_win[int(eval_env.game_winner)] = 1.0
            return u_win, u_train
        finally:
            eval_env.close()

    @torch.no_grad()
    def evaluate_gap(
        self,
        shared_actor: nn.Module,
        br_actor: nn.Module,
        br_seat: int,
        num_matches: Optional[int] = None,
        base_seed: Optional[int] = None,
        deterministic: bool = False,
    ) -> Dict[str, float]:
        if num_matches is None:
            num_matches = self.cfg.gap_matches
        if base_seed is None:
            base_seed = int(self.env.seed)

        shared_frozen = self._clone_frozen_actor(shared_actor)
        br_frozen = self._clone_frozen_actor(br_actor)

        base_actors = [shared_frozen for _ in range(self.env.n_players)]
        br_actors = [shared_frozen for _ in range(self.env.n_players)]
        br_actors[br_seat] = br_frozen

        win_base: List[float] = []
        train_base: List[float] = []
        win_br: List[float] = []
        train_br: List[float] = []

        for k in range(num_matches):
            seed = base_seed + k
            u_win_b, u_train_b = self._run_one_match(base_actors, seed=seed, deterministic=deterministic)
            u_win_r, u_train_r = self._run_one_match(br_actors, seed=seed, deterministic=deterministic)
            win_base.append(float(u_win_b[br_seat]))
            train_base.append(float(u_train_b[br_seat]))
            win_br.append(float(u_win_r[br_seat]))
            train_br.append(float(u_train_r[br_seat]))

        u_win_base = float(np.mean(win_base))
        u_train_base = float(np.mean(train_base))
        u_win_br = float(np.mean(win_br))
        u_train_br = float(np.mean(train_br))

        return {
            "U_win_base": u_win_base,
            "U_train_base": u_train_base,
            "U_win_br": u_win_br,
            "U_train_br": u_train_br,
            "gap_win": u_win_br - u_win_base,
            "gap_train": u_train_br - u_train_base,
        }

    # -------------------------------------------------
    # PPO update / save / load
    # -------------------------------------------------
    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        cfg = self.cfg

        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(batch["act"], dtype=torch.long, device=self.device)
        logp_old = torch.as_tensor(batch["logp"], dtype=torch.float32, device=self.device)
        val_old = torch.as_tensor(batch["val"], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(batch["rew"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(batch["done"], dtype=torch.float32, device=self.device)
        legal_list: List[List[int]] = batch["legal"]

        if "pid" in batch:
            player_ids = torch.as_tensor(batch["pid"], dtype=torch.long, device=self.device)
            if player_ids.shape[0] != rew.shape[0]:
                raise ValueError(
                    f"pid length mismatch: pid={player_ids.shape[0]}, rewards={rew.shape[0]}"
                )

            adv, ret = compute_gae_by_player(
                rewards=rew,
                values=val_old,
                dones=done,
                player_ids=player_ids,
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
            )
        else:
            # BR rollouts contain transitions from only one trainable seat.
            adv, ret = compute_gae_flat(
                rewards=rew,
                values=val_old,
                dones=done,
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
            )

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

    # -------------------------------------------------
    # scheduler helpers
    # -------------------------------------------------
    def _write_json_row(self, path: str, row: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = []
        data.append(row)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _maybe_eval_and_save(self, file_name: str, target_name: str, deterministic_eval: bool = True) -> None:
        while self.current_shared_learner_step >= self.next_eval_shared_step:
            eval_step = int(self.next_eval_shared_step)
            stats = {
                "learner_step": eval_step,
                "random": self.evaluate_vs_java_policy(
                    opponent="random",
                    episodes=50,
                    base_seed=self.env.seed + eval_step + 0,
                    deterministic=deterministic_eval,
                ),
                "osla": self.evaluate_vs_java_policy(
                    opponent="osla",
                    episodes=50,
                    base_seed=self.env.seed + eval_step + 10_000,
                    deterministic=deterministic_eval,
                ),
                "mcts": self.evaluate_vs_java_policy(
                    opponent="mcts",
                    episodes=50,
                    base_seed=self.env.seed + eval_step + 20_000,
                    deterministic=deterministic_eval,
                ),
            }
            stats["random_winrate"] = stats["random"]["learner_win_rate"]
            stats["osla_winrate"] = stats["osla"]["learner_win_rate"]
            stats["mcts_winrate"] = stats["mcts"]["learner_win_rate"]
            print(
                f"[java-baseline eval @ shared_step={eval_step}] "
                f"random={stats['random_winrate']:.4f} "
                f"osla={stats['osla_winrate']:.4f} "
                f"mcts={stats['mcts_winrate']:.4f}"
            )
            eval_json_path = os.path.join(file_name, f"{target_name}_java_baseline_eval_{self.env.seed}.json")
            self._write_json_row(eval_json_path, stats)
            self.next_eval_shared_step += self.cfg.eval_every_shared_steps

        while self.current_shared_learner_step >= self.next_shared_checkpoint_step:
            ckpt_step = int(self.next_shared_checkpoint_step)
            save_path = os.path.join(file_name, f"{target_name}_seed{self.env.seed}_shared_step{ckpt_step}.pt")
            self.save(save_path)
            print(f"Saved shared checkpoint at step {ckpt_step} -> {save_path}")
            self.next_shared_checkpoint_step += self.cfg.save_every_shared_steps

    def _train_for_steps(self, mode: str, target_steps: int, file_name: str, target_name: str, br_pool: Optional[Dict[int, nn.Module]] = None) -> None:
        update_idx = 0
        training_json = os.path.join(file_name, f"{target_name}_training_stats_{self.env.seed}.json")

        while target_steps > 0:
            batch_target = min(self.cfg.target_steps_per_update, target_steps)
            if mode == "shared":
                batch = self.collect_shared_steps(batch_target)
            elif mode == "mixed":
                if br_pool is None or len(br_pool) != self.env.n_players:
                    raise ValueError("mixed mode requires a full br_pool")
                batch = self.collect_shared_vs_br_steps(br_pool=br_pool, target_steps=batch_target)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            metrics = self.update(batch)
            target_steps -= int(batch["learner_steps"])
            update_idx += 1

            total_epoch = max(1, sum(batch["players_win_epoch_count"]))
            total_rounds = max(1, batch["total_rounds"])
            row = {
                "mode": batch["mode"],
                "shared_learner_step": self.current_shared_learner_step,
                "policy_loss": metrics["policy_loss"],
                "value_loss": metrics["value_loss"],
                "entropy": metrics["entropy"],
                "approx_kl": metrics["approx_kl"],
                **{
                    f"player{i}_winrate(epoch)": round(batch["players_win_epoch_count"][i] / total_epoch, 4)
                    for i in range(self.env.n_players)
                },
                **{
                    f"player{i}_winrate(round)": round(batch["players_win_round_count"][i] / total_rounds, 4)
                    for i in range(self.env.n_players)
                },
                "drawn_all_rate": round(batch["all_drawn_count"] / total_rounds, 4),
            }
            self._write_json_row(training_json, row)
            self._maybe_eval_and_save(file_name=file_name, target_name=target_name)

            print(
                f"[{mode} update {update_idx}] shared_step={self.current_shared_learner_step} "
                f"policy_loss={metrics['policy_loss']:.4f} value_loss={metrics['value_loss']:.4f} "
                f"entropy={metrics['entropy']:.4f} kl={metrics['approx_kl']:.6f}"
            )

    def _train_one_br_until_gap(self, train_seat: int, shared_snapshot: nn.Module, file_name: str, target_name: str) -> nn.Module:
        br_trainer = self._make_fresh_trainer()
        br_trainer.env.reset()

        def do_br_training(step_budget: int, tag: str) -> None:
            remaining = step_budget
            while remaining > 0:
                batch_target = min(self.cfg.target_steps_per_update, remaining)
                batch = br_trainer.collect_br_steps(
                    train_seat=train_seat,
                    opponent_actor=shared_snapshot,
                    target_steps=batch_target,
                )
                metrics = br_trainer.update(batch)
                remaining -= int(batch["learner_steps"])
                print(
                    f"[br seat {train_seat} | {tag}] policy_loss={metrics['policy_loss']:.4f} "
                    f"value_loss={metrics['value_loss']:.4f} entropy={metrics['entropy']:.4f} "
                    f"kl={metrics['approx_kl']:.6f}"
                )

        do_br_training(self.cfg.br_init_steps, tag="init")
        gap = self.evaluate_gap(
            shared_actor=shared_snapshot,
            br_actor=br_trainer.actor,
            br_seat=train_seat,
            num_matches=self.cfg.gap_matches,
            base_seed=int(self.env.seed),
            deterministic=False,
        )
        print(f"[br seat {train_seat}] gap_win={gap['gap_win']:.4f} gap_train={gap['gap_train']:.4f}")

        n_ext = 0
        while gap["gap_win"] <= self.cfg.gap_threshold and n_ext < self.cfg.max_br_extensions:
            n_ext += 1
            do_br_training(self.cfg.br_extra_steps, tag=f"ext{n_ext}")
            gap = self.evaluate_gap(
                shared_actor=shared_snapshot,
                br_actor=br_trainer.actor,
                br_seat=train_seat,
                num_matches=self.cfg.gap_matches,
                base_seed=int(self.env.seed) + 1000 * n_ext,
                deterministic=False,
            )
            print(f"[br seat {train_seat}] gap_win={gap['gap_win']:.4f} gap_train={gap['gap_train']:.4f}")

        br_save_path = os.path.join(
            file_name,
            f"{target_name}_seed{self.env.seed}_br_seat{train_seat}_shared{self.current_shared_learner_step}.pt",
        )
        br_trainer.save(br_save_path)
        print(f"Saved BR seat {train_seat} -> {br_save_path}")
        return self._clone_frozen_actor(br_trainer.actor)

    def _build_br_pool(self, file_name: str, target_name: str) -> Dict[int, nn.Module]:
        shared_snapshot = self._clone_frozen_actor(self.actor)
        br_pool: Dict[int, nn.Module] = {}
        for seat in range(self.env.n_players):
            print(f"[BR search] start seat={seat} at shared_step={self.current_shared_learner_step}")
            br_pool[seat] = self._train_one_br_until_gap(
                train_seat=seat,
                shared_snapshot=shared_snapshot,
                file_name=file_name,
                target_name=target_name,
            )
        return br_pool

    # -------------------------------------------------
    # custom self-play main loop
    # -------------------------------------------------
    def train_custom_self_play(self, target_name: str = "pytag_custom", file_name: Optional[str] = None) -> None:
        file_name = file_name or "."
        os.makedirs(file_name, exist_ok=True)

        if self.cfg.shared_warmup_steps > self.cfg.shared_total_steps:
            raise ValueError("shared_warmup_steps cannot exceed shared_total_steps")

        print("=== Phase 1: shared warm-up ===")
        self._train_for_steps(
            mode="shared",
            target_steps=self.cfg.shared_warmup_steps - self.current_shared_learner_step,
            file_name=file_name,
            target_name=target_name,
        )

        next_boundary = self.cfg.shared_warmup_steps
        while self.current_shared_learner_step < self.cfg.shared_total_steps:
            print(f"=== Build fresh BR pool at shared_step={self.current_shared_learner_step} ===")
            br_pool = self._build_br_pool(file_name=file_name, target_name=target_name)

            next_boundary = min(next_boundary + self.cfg.shared_block_steps, self.cfg.shared_total_steps)
            steps_to_go = next_boundary - self.current_shared_learner_step
            if steps_to_go <= 0:
                break
            print(
                f"=== Phase mixed shared-vs-BR: shared_step {self.current_shared_learner_step} -> {next_boundary} ==="
            )
            self._train_for_steps(
                mode="mixed",
                target_steps=steps_to_go,
                file_name=file_name,
                target_name=target_name,
                br_pool=br_pool,
            )

        final_path = os.path.join(file_name, f"{target_name}_seed{self.env.seed}_final.pt")
        self.save(final_path)
        print(f"Training complete. Final shared checkpoint -> {final_path}")

# -------------------------------------------------
# main
# -------------------------------------------------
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

    cfg = PPOConfig(
        target_steps_per_update=args.steps,
        ppo_epochs=args.epochs,
        minibatch_size=args.minibatch,
        gap_threshold=args.gap,
    )

    actor_hidden = (256, 256)
    critic_hidden = (256, 256)
    actor = Actor(env.observation_space, env.action_space, hidden=actor_hidden)
    critic = Critic(env.observation_space, hidden=critic_hidden)
    trainer = PPOTrainer(
        env=env,
        actor=actor,
        critic=critic,
        cfg=cfg,
        device=args.device,
        actor_hidden=actor_hidden,
        critic_hidden=critic_hidden,
    )

    out_dir = f"pytag_custom_{args.n_players}p_models"
    start = time.time()
    trainer.train_custom_self_play(target_name="pytag_custom", file_name=out_dir)

    if args.save:
        trainer.save(args.save)
        print(f"Saved final checkpoint -> {args.save}")

    env.close()
    print(f"Training finished in {time.time() - start:.2f} seconds")

if __name__ == "__main__":
    for i in range(1):
        run_train_main()
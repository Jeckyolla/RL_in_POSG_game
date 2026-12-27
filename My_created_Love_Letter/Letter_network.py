from __future__ import annotations

import os
import re
import time
import json
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Any, Callable
from torch.optim import Adam

from Letter_env import LetterEnv
from cli import parse_args

# ------------------------------- Model -------------------------------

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
    """actor(obs) -> logits[action_dim]"""
    def __init__(self, obs_dim: int, act_dim: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.mlp = MLP(obs_dim, act_dim, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)


class Critic(nn.Module):
    """critic(obs) -> value(scalar)"""
    def __init__(self, obs_dim: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.mlp = MLP(obs_dim, 1, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs).squeeze(-1)


# ------------------------------- Utils: legal-softmax action -------------------------------

@torch.no_grad()
def select_action(env: LetterEnv, observation: torch.Tensor, player_id: int, actor: nn.Module, deterministic: bool = False, ) -> Tuple[int, float, List[int]]:
    """
    return:
        action_idx: int
        logp: float (log prob on legal sub-distribution)
        legal_actions: List[int] (must store, PPO update needs to recompute logp_new)
    """
    # Get the player's hand cards
    card1, card2 = env.Player_hands[player_id]

    # Get the legal actions
    legal_actions = env._available_actions(player_id=player_id, card1=card1, card2=card2)
    if len(legal_actions) == 0:
        raise RuntimeError("No legal actions. Check _available_actions()")

    obs_t = observation
    if obs_t.dim() != 1:
        obs_t = obs_t.view(-1)

    logits = actor(obs_t)
    if logits.dim() != 1:
        logits = logits.view(-1)

    # Only take the legal actions for Softmax (become Policy probability)
    legal_idx = torch.tensor(legal_actions, dtype=torch.long, device=logits.device)
    legal_logits = logits.index_select(0, legal_idx)  # [L]
    dist = torch.distributions.Categorical(logits=legal_logits)

    # Probabilistic action selection
    if deterministic:
        k = int(torch.argmax(legal_logits).item())
    else:
        k = int(dist.sample().item())

    action_idx = int(legal_actions[k])
    logp = float(dist.log_prob(torch.tensor(k, device=logits.device)).item())

    return action_idx, logp, legal_actions

def logp_entropy_with_legal(actor: nn.Module, obs_b: torch.Tensor, act_b: torch.Tensor, legal_list: List[List[int]], ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    compute:
        logp_new: [B] (log prob on legal sub-distribution)
        entropy:  [B] (legal sub-distribution's entropy)
    """
    logits_b = actor(obs_b)                                           # [B, act_dim]

    # Build the legal-action mask of the whole batch at once (True = legal)
    mask_np = np.zeros(tuple(logits_b.shape), dtype=bool)
    rows = np.repeat(np.arange(len(legal_list)), [len(legal) for legal in legal_list])
    mask_np[rows, np.concatenate(legal_list)] = True
    legal_mask = torch.as_tensor(mask_np, device=logits_b.device)

    if not bool(legal_mask.gather(1, act_b.unsqueeze(1)).all()):
        raise ValueError("The batch contains an action that is not in its legal-action list.")

    # Illegal actions get a huge negative logit -> probability 0, no gradient
    logp_all = torch.log_softmax(logits_b.masked_fill(~legal_mask, -1e9), dim=-1)

    logp_new = logp_all.gather(1, act_b.unsqueeze(1)).squeeze(1)      # [B]
    entro = -(logp_all.exp() * logp_all).sum(dim=-1)                  # [B]

    return logp_new, entro

# ------------------------------- GAE -------------------------------
def compute_gae_flat(rewards: torch.Tensor,values: torch.Tensor,dones: torch.Tensor,gamma: float,lam: float,) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute GAE for one chronological trajectory.
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)

    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device,)

    for t in reversed(range(T)):
        if t == T - 1:
            next_value = torch.zeros((),
                dtype=values.dtype,
                device=values.device,)
        else:
            next_value = values[t + 1]

        non_terminal = 1.0 - dones[t]

        delta = (rewards[t] + gamma * next_value * non_terminal - values[t])
        gae = (delta + gamma * lam * non_terminal * gae)
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns

def compute_gae_by_player(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, player_ids: torch.Tensor, gamma: float, lam: float,) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute GAE separately for each player's trajectory.

    The rollout buffer contains interleaved transitions from different
    players, so each player's transitions must be processed independently.
    """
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

# ------------------------------- Config -------------------------------
@dataclass
class PPOConfig:
    # rollout
    target_steps_per_update: int = 16384

    # PPO
    gamma: float = 0.99
    gae_lambda: float = 0.95
    target_kl: float = 0.01
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    minibatch_size: int = 512

    # loss weights
    ent_coef: float = 0.01
    vf_coef: float = 0.5

    # optim
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    max_grad_norm: float = 0.5

    # reward
    round_win_reward: float = 0.05
    match_win_reward: float = 1.0
    match_lose_reward: float = -1.0

# ------------------------------- Trainer -------------------------------
class PPOTrainer:
    def __init__(self, env: LetterEnv, actor: Actor, critic: Critic, cfg: PPOConfig, device: Optional[str] = None, ):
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

    def collect_steps(self) -> Dict[str, Any]:
        """
        Collect target_steps_per_update "action steps" (only current_player generates transition at each step)
        The reward is filled back to the last step of each player by env.info / env.done.
        """
        cfg = self.cfg
        env = self.env

        # For statistics: how many rounds and matches each player won; total rounds; how many times all cards were drawn (draw)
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
        buffer_pid: List[int] = []

        # Record the transition index of the "last action" of each player (used to fill back round/match reward)
        last_idx: List[int] = [-1] * env.n_players

        steps = 0
        while steps < cfg.target_steps_per_update or not env.done:

            pid = env.current_player

            # Get Observations (numpy + tensor type)
            obs_numpy = env.get_observation(player_id=pid)
            obs_tensor = torch.as_tensor(data=obs_numpy, dtype=torch.float32, device=self.device)

            # Input Observation to Critic Model to get Value
            with torch.no_grad():
                value = float(self.critic(obs_tensor).item())

            # Input Observation to Actor Model to get action_idx, Prob, legal_actions
            action_idx, logp, legal_actions = select_action(env=env, observation=obs_tensor, player_id=pid, actor=self.actor, deterministic=False)

            reward, done, info = env.step(action_idx)

            # Save transition to buffer
            buffer_obs.append(obs_numpy)
            buffer_act.append(action_idx)
            buffer_logp.append(logp)
            buffer_value.append(value)
            buffer_reward.append(reward)
            buffer_done.append(float(done))
            buffer_legal.append(legal_actions)
            buffer_pid.append(pid)

            idx = len(buffer_reward) - 1
            last_idx[pid] = idx

            # Check if there are round winners through info
            winners = info["round winners"]

            if winners is not None:
                
                # round winners' reward (winners + 0.05, loser + 0.0)
                for w in winners:
                    j = last_idx[w]
                    if j != -1:
                        buffer_reward[j] += cfg.round_win_reward

                    # For statistics
                    players_win_round_count[int(w)] += 1

                # match winners' reward (winners + 1, losers - 1)
                if done:
                    match_winner = env.game_winner
                    for p in range(env.n_players):
                        j = last_idx[p]
                        if j != -1:
                            buffer_reward[j] += (cfg.match_win_reward if p == match_winner else cfg.match_lose_reward)
                            buffer_done[j] = 1.0

                    # For statistics
                    players_win_epoch_count[match_winner] += 1

                # For statistics
                total_rounds += 1
                if info["all card drawn"] == True:
                    all_drawn_count += 1

            steps += 1

            if env.done and steps < cfg.target_steps_per_update:
                env.reset()
                last_idx = [-1] * env.n_players

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),  # [T, obs_dim]
            "act": np.array(buffer_act, dtype=np.int64),    # [T]
            "logp": np.array(buffer_logp, dtype=np.float32),
            "val": np.array(buffer_value, dtype=np.float32),
            "rew": np.array(buffer_reward, dtype=np.float32),
            "done": np.array(buffer_done, dtype=np.float32),
            "legal": buffer_legal,
            "pid": np.array(buffer_pid, dtype=np.int64),
            "players_win_round_count": players_win_round_count,
            "players_win_epoch_count": players_win_epoch_count,
            "total_rounds": total_rounds,
            "all_drawn_count": all_drawn_count,
        }
    
    def collect_steps_for_seat(self, train_seat: int, opponent_actor: Actor) -> Dict[str, Any]:
        """
        Collect target_steps_per_update steps of "action steps" (only train_seat generates transition at each step)
        The reward is filled back to the last step of each player by env.info / env.done.
        """
        cfg = self.cfg
        env = self.env

        opponent_actor.eval()

        # For statistics: how many rounds and matches each player won; total rounds; how many times all cards were drawn (draw)
        player_win_round_count = [0, 0]
        player_win_epoch_count = [0, 0]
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

        last_idx = -1
        steps = 0

        while steps < cfg.target_steps_per_update or not env.done:
            pid = env.current_player

            obs_np = env.get_observation(player_id=pid)
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

            with torch.inference_mode():
                if pid == train_seat:
                    value = float(self.critic(obs_t).item())
                    action_idx, logp, legal_actions = select_action(env=env, observation=obs_t, player_id=pid, actor=self.actor, deterministic=False)
                else:
                    action_idx, _, legal_actions = select_action(env=env, observation=obs_t, player_id=pid, actor=opponent_actor, deterministic=False)
                    value, logp = 0.0, 0.0

            _, done, info = env.step(action_idx)

            if pid == train_seat:
                buffer_obs.append(obs_np)
                buffer_act.append(int(action_idx))
                buffer_logp.append(float(logp))
                buffer_value.append(float(value))
                buffer_reward.append(0.0)
                buffer_done.append(float(done))
                buffer_legal.append(legal_actions)

                last_idx = len(buffer_reward) - 1
                steps += 1

            # Fill back round / match reward (only fill back train_seat)
            winners = info.get("round winners", None)
            if winners is not None and last_idx != -1:
                if train_seat in winners:
                    buffer_reward[last_idx] += cfg.round_win_reward

                    # For statistics
                    player_win_round_count[0] += 1
                else:
                    player_win_round_count[1] += 1

                if env.done:
                    match_winner = env.game_winner
                    buffer_reward[last_idx] += (cfg.match_win_reward if train_seat == match_winner else cfg.match_lose_reward)
                    buffer_done[last_idx] = 1.0

                    # For statistics
                    if train_seat == match_winner:
                        player_win_epoch_count[0] += 1
                    else:
                        player_win_epoch_count[1] += 1

                # For statistics
                total_rounds += 1
                if info["all card drawn"] == True:
                    all_drawn_count += 1

            if env.done and steps < cfg.target_steps_per_update:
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
            "player_win_round_count": player_win_round_count,
            "player_win_epoch_count": player_win_epoch_count,
            "total_rounds": total_rounds,
            "all_drawn_count": all_drawn_count,
        }
    
    def collect_steps_for_shared(self, br_pool: Dict[int, Actor], br_seats: List[int], rng: Optional[np.random.Generator] = None,) -> Dict[str, Any]:
        """
        Collect transitions generated by the shared policy.

        For each match, one seat is controlled by a fixed BR policy, while all
        remaining seats are controlled by the shared policy. Only transitions
        generated by the shared policy are stored.

        Player IDs are also stored because transitions from multiple players are
        interleaved and GAE must be computed separately for each player.
        """
        cfg = self.cfg
        env = self.env

        if not br_seats:
            raise ValueError("br_seats must contain at least one seat.")

        for seat in br_seats:
            if seat not in br_pool:
                raise KeyError(f"Missing BR actor for seat {seat}.")
            if seat < 0 or seat >= env.n_players:
                raise ValueError(
                    f"Invalid BR seat {seat} for {env.n_players} players."
                )

            br_pool[seat].to(self.device)
            br_pool[seat].eval()

        if rng is None:
            rng = np.random.default_rng(env.seed)

        if getattr(env, "done", False):
            env.reset()

        # Statistics
        players_win_round_count = [0] * env.n_players
        players_win_epoch_count = [0] * env.n_players
        total_epochs = [0] * env.n_players
        total_rounds = 0
        all_drawn_count = 0

        # PPO rollout buffer
        buffer_obs: List[np.ndarray] = []
        buffer_act: List[int] = []
        buffer_logp: List[float] = []
        buffer_value: List[float] = []
        buffer_reward: List[float] = []
        buffer_done: List[float] = []
        buffer_legal: List[List[int]] = []
        buffer_pid: List[int] = []

        # Last stored transition of each shared-policy player
        last_idx = [-1] * env.n_players

        steps = 0

        # One BR seat is sampled and kept fixed for the entire match.
        cur_br_seat = int(rng.choice(br_seats))
        cur_br_actor = br_pool[cur_br_seat]

        while steps < cfg.target_steps_per_update or not env.done:
            pid = env.current_player

            obs = env.get_observation(player_id=pid)
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device,)

            with torch.inference_mode():
                if pid == cur_br_seat:
                    # BR transitions are not stored.
                    action_idx, _, _ = select_action(
                        env=env,
                        observation=obs_t,
                        player_id=pid,
                        actor=cur_br_actor,
                        deterministic=False,
                    )
                else:
                    value = float(self.critic(obs_t).item())

                    action_idx, logp, legal_actions = select_action(
                        env=env,
                        observation=obs_t,
                        player_id=pid,
                        actor=self.actor,
                        deterministic=False,
                    )

            _, done, info = env.step(action_idx)

            # Store only transitions generated by the shared policy.
            if pid != cur_br_seat:
                buffer_obs.append(obs.cpu().numpy())
                buffer_act.append(int(action_idx))
                buffer_logp.append(float(logp))
                buffer_value.append(float(value))
                buffer_reward.append(0.0)
                buffer_done.append(float(done))
                buffer_legal.append(legal_actions)
                buffer_pid.append(int(pid))

                last_idx[pid] = len(buffer_reward) - 1
                steps += 1

            winners = info.get("round winners")

            if winners is not None:
                # Assign the round reward to shared-policy winners.
                for winner in winners:
                    winner = int(winner)

                    if winner == cur_br_seat:
                        continue

                    transition_idx = last_idx[winner]

                    if transition_idx != -1:
                        buffer_reward[transition_idx] += cfg.round_win_reward

                    players_win_round_count[winner] += 1

                if env.done:
                    match_winner = int(env.game_winner)

                    # Mark the last transition of every shared-policy player as
                    # terminal and assign the final match reward.
                    for player_id in range(env.n_players):
                        if player_id == cur_br_seat:
                            continue

                        transition_idx = last_idx[player_id]

                        if transition_idx != -1:
                            if player_id == match_winner:
                                buffer_reward[transition_idx] += (cfg.match_win_reward)
                            else:
                                buffer_reward[transition_idx] += (cfg.match_lose_reward)

                            buffer_done[transition_idx] = 1.0

                        total_epochs[player_id] += 1

                    if match_winner != cur_br_seat:
                        players_win_epoch_count[match_winner] += 1

                total_rounds += 1

                if info.get("all card drawn", False):
                    all_drawn_count += 1

            if env.done and steps < cfg.target_steps_per_update:
                env.reset()
                last_idx = [-1] * env.n_players

                # Sample another BR seat for the next complete match.
                cur_br_seat = int(rng.choice(br_seats))
                cur_br_actor = br_pool[cur_br_seat]

        if not buffer_obs:
            raise RuntimeError(
                "No shared-policy transitions were collected."
            )

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),
            "act": np.asarray(buffer_act, dtype=np.int64),
            "logp": np.asarray(buffer_logp, dtype=np.float32),
            "val": np.asarray(buffer_value, dtype=np.float32),
            "rew": np.asarray(buffer_reward, dtype=np.float32),
            "done": np.asarray(buffer_done, dtype=np.float32),
            "legal": buffer_legal,

            # Used by compute_gae_by_player().
            "pid": np.asarray(buffer_pid, dtype=np.int64),

            "players_win_round_count": players_win_round_count,
            "players_win_epoch_count": players_win_epoch_count,
            "total_rounds": total_rounds,
            "all_drawn_count": all_drawn_count,
            "total_epochs": total_epochs,
        }

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Perform one PPO update for the actor and critic.

        If the rollout contains transitions from multiple interleaved players,
        GAE is computed separately for each player using batch["pid"].
        """
        cfg = self.cfg

        obs = torch.as_tensor(batch["obs"], dtype=torch.float32,device=self.device,)
        act = torch.as_tensor(batch["act"], dtype=torch.long, device=self.device,)
        logp_old = torch.as_tensor(batch["logp"], dtype=torch.float32, device=self.device,)
        val_old = torch.as_tensor(batch["val"], dtype=torch.float32, device=self.device,)
        rew = torch.as_tensor(batch["rew"], dtype=torch.float32, device=self.device,)
        done = torch.as_tensor(batch["done"], dtype=torch.float32, device=self.device,)

        legal_list: List[List[int]] = batch["legal"]

        # Multi-player rollouts contain interleaved transitions from different
        # players. Compute GAE separately for each player's trajectory.
        if "pid" in batch:
            player_ids = torch.as_tensor(
                batch["pid"],
                dtype=torch.long,
                device=self.device,
            )

            if player_ids.shape[0] != rew.shape[0]:
                raise ValueError(
                    f"pid length mismatch: "
                    f"pid={player_ids.shape[0]}, rewards={rew.shape[0]}"
                )

            adv, ret = compute_gae_by_player(
                rewards=rew,
                values=val_old,
                dones=done,
                player_ids=player_ids,
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
            )

        # collect_steps_for_seat() stores transitions from only one trainable
        # player, so a single chronological GAE calculation is sufficient.
        else:
            adv, ret = compute_gae_flat(
                rewards=rew,
                values=val_old,
                dones=done,
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
            )

        # Normalize advantages over the complete PPO batch.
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
                mb_logp_old = logp_old[mb]

                mb_indices = mb.tolist()
                mb_legal = [legal_list[i] for i in mb_indices]

                logp_new, ent = logp_entropy_with_legal(
                    actor=self.actor,
                    obs_b=mb_obs,
                    act_b=mb_act,
                    legal_list=mb_legal,
                )

                # PPO clipped policy objective
                ratio = torch.exp(logp_new - mb_logp_old)

                surr1 = ratio * mb_adv
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - cfg.clip_eps,
                        1.0 + cfg.clip_eps,
                    )
                    * mb_adv
                )

                policy_loss = -torch.min(surr1, surr2).mean()

                # PPO clipped value objective
                value = self.critic(mb_obs).view(-1)

                value_clipped = mb_val_old + torch.clamp(
                    value - mb_val_old,
                    -cfg.clip_eps,
                    cfg.clip_eps,
                )

                v_loss_unclipped = (value - mb_ret) ** 2
                v_loss_clipped = (value_clipped - mb_ret) ** 2

                value_loss = torch.max(
                    v_loss_unclipped,
                    v_loss_clipped,
                ).mean()

                entropy = ent.mean()

                loss = (
                    policy_loss
                    + cfg.vf_coef * value_loss
                    - cfg.ent_coef * entropy
                )

                self.actor_optim.zero_grad()
                self.critic_optim.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters())
                    + list(self.critic.parameters()),
                    cfg.max_grad_norm,
                )

                self.actor_optim.step()
                self.critic_optim.step()

                with torch.no_grad():
                    approx_kl = (
                        mb_logp_old - logp_new
                    ).mean()

                    clip_frac = (
                        torch.abs(ratio - 1.0) > cfg.clip_eps
                    ).float().mean()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.item())
                metrics["approx_kl"] += float(approx_kl.item())
                metrics["clip_frac"] += float(clip_frac.item())

                n_mb += 1

        if n_mb > 0:
            for key in metrics:
                metrics[key] /= n_mb

        return metrics

    def train(self,total_updates: int = 1000,log_every: int = 10,save_every: int = 100,
    target_name: str = None,update_number: int = 0, file_name: str = None) -> None:
        """
        - Directly collect a fixed number of steps: target_steps_per_update
        - Update PPO each time
        """
        for upd in range(1, total_updates + 1):
            batch = self.collect_steps()
            metrics = self.update(batch)

            global_updates = update_number + upd

            if save_every and (global_updates % save_every == 0):
                timestamp = int(time.time())
                save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
                if file_name:
                    save_path = os.path.join(file_name, save_path)
                self.save(save_path, target_updates=update_number + total_updates)
                print(f"Saved checkpoint at updates {global_updates} (timestamp: {timestamp}) -> {save_path}")

            if log_every and (global_updates % log_every == 0):
                print(
                    f"[updates {global_updates}] "
                    f"policy_loss={metrics['policy_loss']:.4f} "
                    f"value_loss={metrics['value_loss']:.4f} "
                    f"entropy={metrics['entropy']:.4f} "
                    f"kl={metrics['approx_kl']:.6f} "
                )

            # For statistics: how many rounds and matches each player won; total rounds; how many times all cards were drawn (draw)
            epoch_total = sum(batch["players_win_epoch_count"])
            round_total = sum(batch["players_win_round_count"])
            state = {
                    "updates": global_updates,
                    "policy_loss": metrics["policy_loss"],
                    "value_loss": metrics["value_loss"],
                    "entropy": metrics["entropy"],
                    "approx_kl": metrics["approx_kl"],
                    **{
                        f"player{i}_winrate(epoch)": round(batch["players_win_epoch_count"][i] / max(epoch_total, 1), 2)
                        for i in range(self.env.n_players)
                    },
                    **{
                        f"player{i}_winrate(round)": round(batch["players_win_round_count"][i] / max(round_total, 1), 2)
                        for i in range(self.env.n_players)
                    },
                    "drawn_all_rate": round(batch["all_drawn_count"] / batch["total_rounds"], 4)
                }
            
            save_json_path = f"{target_name}_training_stats.json"
            if file_name:
                save_json_path = os.path.join(file_name, save_json_path)
            if os.path.exists(save_json_path):
                with open(save_json_path, "r") as f:
                    data = json.load(f)
            else:
                data = []

            data.append(state)

            # save
            with open(save_json_path, "w") as f:
                json.dump(data, f, indent=2)

        # Always keep the final model, even when total_updates is not a multiple of save_every.
        if total_updates > 0 and not (save_every and global_updates % save_every == 0):
            save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
            if file_name:
                save_path = os.path.join(file_name, save_path)
            self.save(save_path, target_updates=update_number + total_updates)
            print(f"Saved final checkpoint at updates {global_updates} -> {save_path}")

    def train_br(self, train_seat: int, opponent_actor: Actor, total_updates: int = 1000, log_every: int = 10, save_every: int = 20, target_name: str = None, update_number: int = 0, file_name: str = None) -> None:
        for upd in range(1, total_updates + 1):
            batch = self.collect_steps_for_seat(train_seat=train_seat, opponent_actor=opponent_actor)
            metrics = self.update(batch)

            global_updates = update_number + upd

            if save_every and (global_updates % save_every == 0):
                timestamp = int(time.time())
                save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
                if file_name:
                    save_path = os.path.join(file_name, save_path)
                self.save(save_path, target_updates=update_number + total_updates)
                print(f"Saved BR checkpoint for seat {train_seat} at updates {global_updates} (timestamp: {timestamp}) -> {save_path}")

            if log_every and (global_updates % log_every == 0):
                print(
                    f"[BR seat {train_seat} updates {global_updates}] "
                    f"policy_loss={metrics['policy_loss']:.4f} "
                    f"value_loss={metrics['value_loss']:.4f} "
                    f"entropy={metrics['entropy']:.4f} "
                    f"kl={metrics['approx_kl']:.6f} "
                )
            
            # For statistics: how many rounds and matches each player won; total rounds; how many times all cards were drawn (draw)
            epoch_total = sum(batch["player_win_epoch_count"])
            round_total = sum(batch["player_win_round_count"])
            state = {
                    "updates": global_updates,
                    "policy_loss": metrics["policy_loss"],
                    "value_loss": metrics["value_loss"],
                    "entropy": metrics["entropy"],
                    "approx_kl": metrics["approx_kl"],
                    f"player{train_seat}_winrate(epoch)": round(batch["player_win_epoch_count"][0] / max(epoch_total, 1), 2),
                    f"player{train_seat}_winrate(round)": round(batch["player_win_round_count"][0] / max(round_total, 1), 2),
                    "drawn_all_rate": round(batch["all_drawn_count"] / max(batch["total_rounds"], 1), 4)
                }
            
            save_json_path = f"{target_name}_training_stats.json"
            if file_name:
                save_json_path = os.path.join(file_name, save_json_path)
            if os.path.exists(save_json_path):
                with open(save_json_path, "r") as f:
                    data = json.load(f)
            else:
                data = []
            data.append(state)
            # save
            with open(save_json_path, "w") as f:
                json.dump(data, f, indent=2)

        # Always keep the final model, even when total_updates is not a multiple of save_every.
        if total_updates > 0 and not (save_every and global_updates % save_every == 0):
            save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
            if file_name:
                save_path = os.path.join(file_name, save_path)
            self.save(save_path, target_updates=update_number + total_updates)
            print(f"Saved final BR checkpoint for seat {train_seat} at updates {global_updates} -> {save_path}")

    def train_shared(self, rng: np.random.Generator, br_pool: Dict[int, Actor], br_seats: List[int], total_updates: int = 1000, log_every: int = 10, save_every: int = 20, target_name: str = None, update_number: int = 0, file_name: str = None) -> None:
        for upd in range(1, total_updates + 1):
            batch = self.collect_steps_for_shared(br_pool=br_pool, br_seats=br_seats, rng=rng)
            metrics = self.update(batch)
            global_updates = update_number + upd

            if save_every and (global_updates % save_every == 0):
                timestamp = int(time.time())
                save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
                if file_name:
                    save_path = os.path.join(file_name, save_path)
                self.save(save_path, target_updates=update_number + total_updates)
                print(f"Saved checkpoint at updates {global_updates} (timestamp: {timestamp}) -> {save_path}")

            if log_every and (global_updates % log_every == 0):
                print(
                    f"[updates {global_updates}] "
                    f"policy_loss={metrics['policy_loss']:.4f} "
                    f"value_loss={metrics['value_loss']:.4f} "
                    f"entropy={metrics['entropy']:.4f} "
                    f"kl={metrics['approx_kl']:.6f} "
                )

            # For statistics: how many rounds and matches each player won; total rounds; how many times all cards were drawn (draw)
            epoch_total = batch["total_epochs"]
            state = {
                    "updates": global_updates,
                    "policy_loss": metrics["policy_loss"],
                    "value_loss": metrics["value_loss"],
                    "entropy": metrics["entropy"],
                    "approx_kl": metrics["approx_kl"],
                    **{
                        f"player{i}_winrate(epoch)": round(batch["players_win_epoch_count"][i] / max(epoch_total[i], 1), 2)
                        for i in range(self.env.n_players)
                    },
                    "drawn_all_rate": round(batch["all_drawn_count"] / max(batch["total_rounds"], 1), 4)
                }
            
            save_json_path = f"{target_name}_training_stats.json"
            if file_name:
                save_json_path = os.path.join(file_name, save_json_path)
            if os.path.exists(save_json_path):
                with open(save_json_path, "r") as f:
                    data = json.load(f)
            else:
                data = []

            data.append(state)

            # save
            with open(save_json_path, "w") as f:
                json.dump(data, f, indent=2)

        # Always keep the final model, even when total_updates is not a multiple of save_every.
        if total_updates > 0 and not (save_every and global_updates % save_every == 0):
            save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
            if file_name:
                save_path = os.path.join(file_name, save_path)
            self.save(save_path, target_updates=update_number + total_updates)
            print(f"Saved final checkpoint at updates {global_updates} -> {save_path}")

    def save(self, path: str, target_updates: Optional[int] = None) -> None:
        """
        target_updates: the number of updates this training was planned to reach. A checkpoint whose
        updates are below it comes from an unfinished training (see load_latest_trainer_or_new).
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Write to a temporary file first, so an interruption never leaves a broken .pt file
        tmp_path = path + ".tmp"
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optim_state_dict": self.actor_optim.state_dict(),
                "critic_optim_state_dict": self.critic_optim.state_dict(),
                "cfg": vars(self.cfg),
                "target_updates": target_updates,
            },
            tmp_path,
        )
        os.replace(tmp_path, path)

    def load(self, path: str, strict: bool = True) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=strict)
        self.critic.load_state_dict(ckpt["critic_state_dict"], strict=strict)
        if "actor_optim_state_dict" in ckpt:
            self.actor_optim.load_state_dict(ckpt["actor_optim_state_dict"])
        if "critic_optim_state_dict" in ckpt:
            self.critic_optim.load_state_dict(ckpt["critic_optim_state_dict"])


PolicyFn = Callable[[LetterEnv, torch.Tensor, int, bool], int]

@torch.no_grad()
def make_policy_from_actor(actor: nn.Module, device: torch.device) -> PolicyFn:
    """Let Actor network be wrapped into a callable policy function."""
    actor.eval()

    def _policy(env: LetterEnv, obs_tensor: torch.Tensor, player_id: int, deterministic: bool) -> int:
        obs_tensor = obs_tensor.to(device)
        if obs_tensor.dim() != 1:
            obs_tensor = obs_tensor.view(-1)
        action_idx, _, _ = select_action(env=env, observation=obs_tensor, player_id=player_id, actor=actor, deterministic=deterministic)
        return action_idx

    return _policy


def run_one_match(
    n_players: int, policies_by_seat: List[PolicyFn], cfg: PPOConfig,
    seed: Optional[int] = None, deterministic: bool = False, device: Optional[torch.device] = None,) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run a complete match and return:
      - U_win:   [n_players], winner=1, others=0
      - U_train: [n_players], round(+0.05) + match(+1/-1)
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    env = LetterEnv(n_players=n_players, seed=seed, verbose=False)
    if env.done:
        env.reset()

    U_train = np.zeros(n_players, dtype=np.float32)

    while True:
        pid = env.current_player
        obs_np = env.get_observation(player_id=pid)
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)

        action_idx = policies_by_seat[pid](env, obs_t, pid, deterministic)

        _, done, info = env.step(action_idx)

        winners = info.get("round winners", None)
        if winners is not None:
            for w in winners:
                U_train[int(w)] += cfg.round_win_reward

        if done:
            winner = int(env.game_winner)
            for p in range(n_players):
                U_train[p] += (cfg.match_win_reward if p == winner else cfg.match_lose_reward)
            break

    U_win = np.zeros(n_players, dtype=np.float32)
    U_win[int(env.game_winner)] = 1.0
    return U_win, U_train

def evaluate_gap(
    n_players: int,
    shared_policy: PolicyFn, br_policy: PolicyFn, br_seat: int, cfg: PPOConfig,
    num_matches: int = 200, base_seed: int = 0,
    deterministic: bool = False, device: Optional[torch.device] = None,) -> Dict[str, float]:
    """
    baseline: All seat use shared_policy
    BR-eval: br_seat use br_policy, else use shared_policy
    """
    if device is None:
        device = torch.device("cpu")

    base_policies = [shared_policy for _ in range(n_players)]
    br_policies = [shared_policy for _ in range(n_players)]
    br_policies[br_seat] = br_policy

    win_base, train_base = [], []
    win_br, train_br = [], []

    for k in range(num_matches):
        seed = base_seed + k

        U_win_b, U_train_b = run_one_match(n_players, policies_by_seat=base_policies, cfg=cfg, seed=seed, deterministic=deterministic, device=device)
        U_win_r, U_train_r = run_one_match(n_players, policies_by_seat=br_policies, cfg=cfg, seed=seed, deterministic=deterministic, device=device)

        win_base.append(float(U_win_b[br_seat]))
        train_base.append(float(U_train_b[br_seat]))
        win_br.append(float(U_win_r[br_seat]))
        train_br.append(float(U_train_r[br_seat]))

    U_win_base = float(np.mean(win_base))
    U_train_base = float(np.mean(train_base))
    U_win_br = float(np.mean(win_br))
    U_train_br = float(np.mean(train_br))

    return {
        "U_win_base": U_win_base,
        "U_train_base": U_train_base,
        "U_win_br": U_win_br,
        "U_train_br": U_train_br,
        "gap_win": U_win_br - U_win_base,
        "gap_train": U_train_br - U_train_base,
    }

def run_full_pipeline():
    args = parse_args()

    def set_global_seed(seed: int) -> None:
        """Set RNG seeds for python/numpy/torch (+cuda)."""
        seed = int(seed) & 0xFFFFFFFF
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    env = LetterEnv(n_players=args.n_players, seed=args.seed, verbose=False)
    print(f"Initialized environment with seed={env.seed} and n_players={env.n_players}")

    set_global_seed(env.seed)

    cfg = PPOConfig(
        target_steps_per_update=args.steps,
        ppo_epochs=args.epochs,
        minibatch_size=args.minibatch,
    )

    obs_dim = env.observation_space
    act_dim = env.action_space

    def gen_name(target_name: str, generation: int) -> str:
        """Checkpoint/stat prefix of one generation, e.g. shared_2p_gen1."""
        return f"{target_name}_gen{generation}"

    def create_new_trainer() -> "PPOTrainer":
        a = Actor(obs_dim, act_dim, hidden=(256, 256))
        c = Critic(obs_dim, hidden=(256, 256))
        t = PPOTrainer(env, a, c, cfg=cfg, device=args.device)
        return t

    def list_checkpoints(folder_path: str, target_name: str) -> List[Tuple[int, int, str]]:
        """
        All checkpoints of target_name as (generation, updates, path), newest first.
        File format: {target_name}_gen{G}_seed{S}_updates{N}.pt
        """
        pattern = re.compile(rf"^{re.escape(target_name)}_gen(\d+)_seed.*_updates(\d+)\.pt$")
        found = []
        for name in os.listdir(folder_path):
            m = pattern.match(name)
            if m:
                found.append((int(m.group(1)), int(m.group(2)), os.path.join(folder_path, name)))
        return sorted(found, reverse=True)

    def read_target_updates(path: str, updates: int) -> int:
        """Planned number of updates of a checkpoint. Files without this record count as finished."""
        target = torch.load(path, map_location="cpu").get("target_updates")
        return updates if target is None else int(target)

    def load_latest_trainer_or_new(folder_path: str, target_name: str,) -> Tuple[Optional[str], int, int, "PPOTrainer"]:
        """
        Load the newest FINISHED checkpoint of target_name: highest generation first, then highest
        updates within that generation. Checkpoints of an interrupted training are skipped here;
        resume_or_new() continues them.
        Returns (path, generation, updates, trainer); path is None when nothing was found.
        """
        trainer = create_new_trainer()
        for gen, updates, path in list_checkpoints(folder_path, target_name):
            if updates >= read_target_updates(path, updates):
                trainer.load(path)
                return path, gen, updates, trainer
        print(f"No finished model found in {folder_path} (expected {target_name}_gen<G>_seed<S>_updates<N>.pt)")
        return None, 0, 0, trainer

    def resume_or_new(folder_path: str, target_name: str, generation: int, total_updates: int) -> Tuple["PPOTrainer", int, int]:
        """
        Trainer for a generation that is not finished yet: continue its interrupted training if there
        is a checkpoint, otherwise start from a fresh network.
        Returns (trainer, updates already done, updates still to do).
        """
        trainer = create_new_trainer()
        if total_updates <= 0:
            return trainer, 0, 0
        for gen, updates, path in list_checkpoints(folder_path, target_name):
            if gen != generation:
                continue
            target = read_target_updates(path, updates)
            trainer.load(path)
            print(f"Resuming interrupted training: {path} ({updates}/{target} updates)")

            # Drop the statistics logged after this checkpoint, those updates will be trained again
            stats_path = os.path.join(folder_path, f"{gen_name(target_name, generation)}_training_stats.json")
            if os.path.exists(stats_path):
                with open(stats_path, "r") as f:
                    data = json.load(f)
                with open(stats_path, "w") as f:
                    json.dump([d for d in data if d["updates"] <= updates], f, indent=2)
            return trainer, updates, target - updates
        return trainer, 0, total_updates

    file_name = f"./{args.n_players}_player_models"
    os.makedirs(file_name, exist_ok=True)
    # Every new shared / BR policy starts from a fresh network and gets its own generation number,
    # so earlier generations are never overwritten. Updates are counted per generation from 0.
    # The self-play shared policy and the first BR of each seat are generation 0.
    shared_target = f"shared_{args.n_players}p"
    path, shared_gen, current_updates, shared_trainer = load_latest_trainer_or_new(folder_path=file_name, target_name=shared_target,)
    if path is None:
        print("No shared model found, Training shared policy by self play (generation 0).")
        shared_trainer, done_updates, left_updates = resume_or_new(file_name, shared_target, shared_gen, args.updates)
        shared_trainer.train(total_updates=left_updates, log_every=args.log_every, save_every=args.save_every, target_name=gen_name(shared_target, shared_gen), update_number=done_updates, file_name = file_name)
        current_updates = done_updates + left_updates
    else:
        print("Loaded shared:", path, f"(generation: {shared_gen}, updates: {current_updates})")

    current_gen_list, current_updates_list, br_trainers = [], [], []
    for train_seat in range(0, env.n_players):
        br_target = f"br_seat{train_seat}"
        path, br_gen, br_updates, br_trainer = load_latest_trainer_or_new(folder_path=file_name, target_name=br_target,)
        if path is None:
            print(f"No BR model found for seat {train_seat}, Training BR for seat {train_seat} against shared policy (generation 0).")
            opponent_actor = shared_trainer.actor
            opponent_actor.eval()
            print(f"Starting training BR for seat {train_seat} (updates: {args.br_updates})")
            br_trainer, done_updates, left_updates = resume_or_new(file_name, br_target, br_gen, args.br_updates)
            br_trainer.train_br(train_seat=train_seat, opponent_actor=opponent_actor, total_updates=left_updates, log_every=args.log_every, save_every=args.save_every, target_name=gen_name(br_target, br_gen), update_number=done_updates, file_name=file_name)
            br_updates = done_updates + left_updates
        else:
            print(f"Loaded BR for seat {train_seat}: {path} (generation: {br_gen}, updates: {br_updates})")
        current_gen_list.append(br_gen)
        current_updates_list.append(br_updates)
        br_trainers.append(br_trainer)

    if args.gap:
        env.reset()
        print("\nEvaluating gap between shared policy and BR policies...")
        print("env's seed:", env.seed)

        shared_trainer.actor.eval()
        shared_policy = make_policy_from_actor(actor=shared_trainer.actor, device=shared_trainer.device)

        for seat, br_trainer in enumerate(br_trainers):
            br_trainer.actor.eval()
            br_policy = make_policy_from_actor(actor=br_trainer.actor, device=br_trainer.device)

            stats = evaluate_gap(
                n_players=env.n_players,
                shared_policy=shared_policy,
                br_policy=br_policy,
                br_seat=seat,
                cfg=cfg,
                num_matches=1000,
                base_seed=env.seed,
                deterministic=False,
                device=shared_trainer.device,
            )

            print(f"\n=== Gap evaluation for BR seat {seat} ===")
            print(f"U_win_base:   {stats['U_win_base']:.4f}")
            print(f"U_train_base: {stats['U_train_base']:.4f}")
            print(f"U_win_br:     {stats['U_win_br']:.4f}")
            print(f"U_train_br:   {stats['U_train_br']:.4f}")
            print(f"gap_win:      {stats['gap_win']:.4f}")
            print(f"gap_train:    {stats['gap_train']:.4f}")

    if args.br_training:
        opponent_actor = shared_trainer.actor
        opponent_actor.eval()

        # Note: the new BRs trained here are NOT put back into br_trainers. If --shared_training is
        # also given in the same run, the shared stage below still uses the BRs loaded at startup.
        for seat, _ in enumerate(br_trainers):
            new_br_gen = current_gen_list[seat] + 1
            new_br_trainer, done_updates, left_updates = resume_or_new(file_name, f"br_seat{seat}", new_br_gen, args.br_updates)
            new_br_target = gen_name(f"br_seat{seat}", new_br_gen)
            print(f"Starting training new BR for seat {seat} (generation: {new_br_gen}, updates: {args.br_updates})")

            new_br_trainer.train_br(
                train_seat=seat,
                opponent_actor=opponent_actor,
                total_updates=left_updates,
                log_every=args.log_every,
                save_every=args.save_every,
                target_name=new_br_target,
                update_number=done_updates,
                file_name=file_name,
            )

            new_br_policy = make_policy_from_actor(actor=new_br_trainer.actor, device=new_br_trainer.device)
            opponent_policy = make_policy_from_actor(actor=shared_trainer.actor, device=shared_trainer.device)

            stats = evaluate_gap(
                n_players=env.n_players,
                shared_policy=opponent_policy,
                br_policy=new_br_policy,
                br_seat=seat,
                cfg=cfg,
                num_matches=1000,
                base_seed=env.seed,
                deterministic=False,
                device=shared_trainer.device,
            )

            new_updates_number = done_updates + left_updates
            print(f"\n=== Gap evaluation after target BR training for seat {seat} (generation: {new_br_gen}, updates: {new_updates_number}) ===")
            print(f"U_win_base:   {stats['U_win_base']:.4f}")
            print(f"U_train_base: {stats['U_train_base']:.4f}")
            print(f"U_win_br:     {stats['U_win_br']:.4f}")
            print(f"U_train_br:   {stats['U_train_br']:.4f}")
            print(f"gap_win:      {stats['gap_win']:.4f}")
            print(f"gap_train:    {stats['gap_train']:.4f}")

            cnt = 0
            while stats["gap_win"] < 0 and cnt < 3:
                print(
                    f"Warning: After target BR training, gap_win for seat {seat} is negative "
                    f"({stats['gap_win']:.4f}). Consider increasing br_updates or checking training stability."
                )

                new_br_trainer.train_br(
                    train_seat=seat,
                    opponent_actor=opponent_actor,
                    total_updates=50,
                    log_every=args.log_every,
                    save_every=args.save_every,
                    target_name=new_br_target,
                    update_number=new_updates_number,
                    file_name=file_name,
                )
                new_updates_number += 50
                cnt += 1

                # Renew the policy(otherwise it will still use the old actor's policy for reference)
                new_br_policy = make_policy_from_actor(actor=new_br_trainer.actor, device=new_br_trainer.device)

                stats = evaluate_gap(
                    n_players=env.n_players,
                    shared_policy=opponent_policy,
                    br_policy=new_br_policy,
                    br_seat=seat,
                    cfg=cfg,
                    num_matches=1000,
                    base_seed=env.seed,
                    deterministic=False,
                    device=shared_trainer.device,
                )

                print(f"\n=== Gap evaluation after target BR training for seat {seat} (generation: {new_br_gen}, updates: {new_updates_number}) ===")
                print(f"U_win_base:   {stats['U_win_base']:.4f}")
                print(f"U_train_base: {stats['U_train_base']:.4f}")
                print(f"U_win_br:     {stats['U_win_br']:.4f}")
                print(f"U_train_br:   {stats['U_train_br']:.4f}")
                print(f"gap_win:      {stats['gap_win']:.4f}")
                print(f"gap_train:    {stats['gap_train']:.4f}")

    if args.shared_training:
        rng = np.random.default_rng(env.seed)
        for br_trainer in br_trainers:
            br_trainer.actor.eval()
        br_pool = {seat: br_trainers[seat].actor for seat in range(env.n_players)}
        new_shared_gen = shared_gen + 1
        new_shared_target = gen_name(shared_target, new_shared_gen)
        print(f"Starting shared policy training against BR pool (generation: {new_shared_gen}, updates: {args.updates})")
        new_shared_trainer, done_updates, left_updates = resume_or_new(file_name, shared_target, new_shared_gen, args.updates)
        new_shared_trainer.train_shared(rng=rng, br_pool=br_pool, br_seats=list(range(env.n_players)), total_updates=left_updates, log_every=args.log_every, save_every=args.save_every, target_name=new_shared_target, update_number=done_updates, file_name=file_name)

        fair_gap = 0.0

        opponent_actor = shared_trainer.actor
        opponent_actor.eval()

        for seat, br_trainer in enumerate(br_trainers):
            
            new_shared_policy = make_policy_from_actor(actor=new_shared_trainer.actor, device=new_shared_trainer.device)
            old_shared_policy = make_policy_from_actor(actor=opponent_actor, device=shared_trainer.device)
            br_policy = make_policy_from_actor(actor=br_trainer.actor, device=br_trainer.device)

            state_old = evaluate_gap(
                n_players=env.n_players,
                shared_policy=old_shared_policy,
                br_policy=br_policy,
                br_seat=seat,
                cfg=cfg,
                num_matches=1000,
                base_seed=env.seed,
                deterministic=False,
                device=new_shared_trainer.device,
            )

            state_new = evaluate_gap(
                n_players=env.n_players,
                shared_policy=new_shared_policy,
                br_policy=br_policy,
                br_seat=seat,
                cfg=cfg,
                num_matches=1000,
                base_seed=env.seed,
                deterministic=False,
                device=new_shared_trainer.device,
            )

            print(f"\n=== Gap evaluation for new shared policy ===")
            print(f"U_win_base:   {state_new['U_win_base']:.4f}")
            print(f"U_win_br:     {state_new['U_win_br']:.4f}")
            print(f"gap_win:      {state_new['gap_win']:.4f}")
            print("=== Gap evaluation for old shared policy ===")
            print(f"U_win_base:   {state_old['U_win_base']:.4f}")
            print(f"U_win_br:     {state_old['U_win_br']:.4f}")
            print(f"gap_win:      {state_old['gap_win']:.4f}")

            delta = state_new["gap_win"] - state_old["gap_win"]
            fair_gap = max(delta, fair_gap)
        
        new_updates_number = done_updates + left_updates
        cnt = 0
        while fair_gap > 0.04 and cnt < 3:
            cnt += 1
            print(
                "Warning: After shared training, the maximum gap increase "
                f"across BR seats is still positive ({fair_gap:.4f})."
            )
            new_shared_trainer.train_shared(rng=rng, br_pool=br_pool, br_seats=list(range(env.n_players)), total_updates=50, log_every=args.log_every, save_every=args.save_every, target_name=new_shared_target, update_number=new_updates_number, file_name=file_name)

            new_updates_number += 50
            fair_gap = 0.0

            for seat, br_trainer in enumerate(br_trainers):
                new_shared_policy = make_policy_from_actor(actor=new_shared_trainer.actor, device=new_shared_trainer.device)
                br_policy = make_policy_from_actor(actor=br_trainer.actor, device=br_trainer.device)

                state_old = evaluate_gap(
                    n_players=env.n_players,
                    shared_policy=old_shared_policy,
                    br_policy=br_policy,
                    br_seat=seat,
                    cfg=cfg,
                    num_matches=1000,
                    base_seed=env.seed,
                    deterministic=False,
                    device=new_shared_trainer.device,
                )

                state_new = evaluate_gap(
                    n_players=env.n_players,
                    shared_policy=new_shared_policy,
                    br_policy=br_policy,
                    br_seat=seat,
                    cfg=cfg,
                    num_matches=1000,
                    base_seed=env.seed,
                    deterministic=False,
                    device=new_shared_trainer.device,
                )

                print(f"\n=== Gap evaluation for new shared policy ===")
                print(f"U_win_base:   {state_new['U_win_base']:.4f}")
                print(f"U_win_br:     {state_new['U_win_br']:.4f}")
                print(f"gap_win:      {state_new['gap_win']:.4f}")
                print("=== Gap evaluation for old shared policy ===")
                print(f"U_win_base:   {state_old['U_win_base']:.4f}")
                print(f"U_win_br:     {state_old['U_win_br']:.4f}")
                print(f"gap_win:      {state_old['gap_win']:.4f}")

                delta = state_new["gap_win"] - state_old["gap_win"]
                fair_gap = max(delta, fair_gap)

if __name__ == "__main__":
    run_full_pipeline()
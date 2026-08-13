from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

# Poker_env.py uses ACTION_DIM = 5:
# FOLD, CHECK_CALL, RAISE_HALF_POT, RAISE_POT, ALL_IN
ACTION_DIM = 5

# ------------------------------- Observation layout -------------------------------

@dataclass(frozen=True)
class PokerObsLayout:
    obs_dim: int
    card_blocks: int
    other_dim: int

POKER_OBS_LAYOUTS: Dict[str, PokerObsLayout] = {
    # visible observation:
    # private_cards_52, visible_cards_52, other_features_25
    "visible": PokerObsLayout(obs_dim=129, card_blocks=2, other_dim=25),

    # knowledge observation:
    # visible observation + within-hand memory features_32
    # 129 + 32 = 161
    "knowledge": PokerObsLayout(obs_dim=161, card_blocks=2, other_dim=57),
}

OBS_MODE_ALIASES: Dict[str, str] = {
    "flat": "visible",
    "structured": "knowledge",
}

def normalize_obs_mode(obs_mode: str) -> str:
    return OBS_MODE_ALIASES.get(obs_mode, obs_mode)

def get_poker_obs_layout(obs_mode: str) -> PokerObsLayout:
    obs_mode = normalize_obs_mode(obs_mode)
    if obs_mode not in POKER_OBS_LAYOUTS:
        raise ValueError(f"Unknown obs_mode={obs_mode}. Expected one of {list(POKER_OBS_LAYOUTS)}")
    return POKER_OBS_LAYOUTS[obs_mode]

# ------------------------------- Model -------------------------------

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(256,256)):
        super().__init__()

        layers = []
        last = in_dim

        for h in hidden:
            layers += [
                nn.Linear(last, h),
                nn.ReLU(),
            ]
            last = h

        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class CardCNN(nn.Module):
    def __init__(self, out_dim: int = 64):
        super().__init__()

        # Scan along the rank dimension
        self.cnn = nn.Sequential(

            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 1), padding=(1, 0),),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 1), padding=(1, 0),),
            nn.ReLU(),
            nn.Conv2d( in_channels=64, out_channels=64, kernel_size=(1, 4),),
            nn.ReLU(),

            nn.Flatten(),
        )

        self.proj = nn.Sequential(nn.Linear(64 * 13, out_dim),nn.ReLU(),)

    def forward(self, card_blocks: torch.Tensor):

        was_2d = False
        if card_blocks.dim() == 2:
            card_blocks = card_blocks.unsqueeze(0)
            was_2d = True

        bsz, n_blocks, _ = card_blocks.shape

        x = card_blocks.reshape(bsz * n_blocks, 4, 13)

        x = x.transpose(1, 2)   # [4,13] -> [13,4]
        x = x.unsqueeze(1)      # [B*N,1,13,4]

        x = self.cnn(x)
        x = self.proj(x)
        x = x.reshape(bsz, n_blocks * x.shape[-1])

        if was_2d:
            x = x.squeeze(0)

        return x

class PokerEncoder(nn.Module):
    """
    Observation encoder shared by Actor and Critic.

    - 52 dim card blocks: use CardCNN
    - other features: use MLP
    - finally concat and fusion
    """

    def __init__(self,obs_mode: str = "visible",card_embed_dim: int = 64,other_hidden: Sequence[int] = (128,),fusion_hidden: Sequence[int] = (256,),out_dim: int = 256,):
        super().__init__()
        self.obs_mode = normalize_obs_mode(obs_mode)
        self.layout = get_poker_obs_layout(self.obs_mode)

        self.card_cnn = CardCNN(out_dim=card_embed_dim)
        self.other_mlp = MLP(
            in_dim=self.layout.other_dim,
            out_dim=128,
            hidden=other_hidden,
        )

        fusion_in_dim = self.layout.card_blocks * card_embed_dim + 128
        self.fusion = MLP(
            in_dim=fusion_in_dim,
            out_dim=out_dim,
            hidden=fusion_hidden,
        )
        self.out_dim = int(out_dim)

    def split_obs(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        was_1d = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            was_1d = True

        if obs.dim() != 2:
            raise ValueError(f"obs must be [obs_dim] or [B, obs_dim], got {tuple(obs.shape)}")

        if obs.shape[-1] != self.layout.obs_dim:
            raise ValueError(
                f"obs_dim mismatch for obs_mode={self.obs_mode}: "
                f"got {obs.shape[-1]}, expected {self.layout.obs_dim}"
            )

        card_dim = self.layout.card_blocks * 52
        card_blocks = obs[:, :card_dim].reshape(obs.shape[0], self.layout.card_blocks, 52)
        other_features = obs[:, card_dim:]

        if other_features.shape[-1] != self.layout.other_dim:
            raise RuntimeError(
                f"other_dim mismatch for obs_mode={self.obs_mode}: "
                f"got {other_features.shape[-1]}, expected {self.layout.other_dim}"
            )

        if was_1d:
            return card_blocks.squeeze(0), other_features.squeeze(0)
        return card_blocks, other_features

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        was_1d = obs.dim() == 1
        if was_1d:
            obs = obs.unsqueeze(0)

        card_blocks, other_features = self.split_obs(obs)

        card_emb = self.card_cnn(card_blocks)
        other_emb = self.other_mlp(other_features)
        h = torch.cat([card_emb, other_emb], dim=-1)
        h = self.fusion(h)

        if was_1d:
            h = h.squeeze(0)
        return h

class Actor(nn.Module):
    """actor(obs) -> logits[action_dim]"""

    def __init__(self,obs_dim: Optional[int] = None,act_dim: int = ACTION_DIM,obs_mode: str = "visible",hidden: Sequence[int] = (256,),card_embed_dim: int = 64,):
        super().__init__()

        obs_mode = normalize_obs_mode(obs_mode)
        layout = get_poker_obs_layout(obs_mode)
        if obs_dim is not None and int(obs_dim) != layout.obs_dim:
            raise ValueError(f"obs_dim={obs_dim} does not match obs_mode={obs_mode} dim={layout.obs_dim}")

        self.obs_dim = layout.obs_dim
        self.act_dim = int(act_dim)
        self.obs_mode = obs_mode

        self.encoder = PokerEncoder(
            obs_mode=obs_mode,
            card_embed_dim=card_embed_dim,
            fusion_hidden=hidden,
            out_dim=256,
        )
        self.head = nn.Linear(self.encoder.out_dim, self.act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.encoder(obs)
        return self.head(h)

class Critic(nn.Module):
    """critic(obs) -> value(scalar)"""

    def __init__(self,obs_dim: Optional[int] = None,obs_mode: str = "visible",hidden: Sequence[int] = (256,),card_embed_dim: int = 64,):
        super().__init__()

        obs_mode = normalize_obs_mode(obs_mode)
        layout = get_poker_obs_layout(obs_mode)
        if obs_dim is not None and int(obs_dim) != layout.obs_dim:
            raise ValueError(f"obs_dim={obs_dim} does not match obs_mode={obs_mode} dim={layout.obs_dim}")

        self.obs_dim = layout.obs_dim
        self.obs_mode = obs_mode

        self.encoder = PokerEncoder(
            obs_mode=obs_mode,
            card_embed_dim=card_embed_dim,
            fusion_hidden=hidden,
            out_dim=256,
        )
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.encoder(obs)
        return self.head(h).squeeze(-1)

# ------------------------------- Utils: legal-softmax action -------------------------------

def _extract_legal_actions_from_env(env: Any, player_id: int) -> List[int]:
    """
    Optional fallback.

    In the PPOTrainer, we will directly use the legal_action_ids returned by Poker_env.reset()/step().
    This fallback is just to allow external calls to select_action without manually passing legal_action_ids.
    """
    if hasattr(env, "env") and hasattr(env.env, "get_state") and hasattr(env, "_extract_legal_action_ids"):
        state = env.env.get_state(player_id)
        return list(env._extract_legal_action_ids(state))

    raise ValueError("legal_action_ids is required unless env exposes env.env.get_state() and env._extract_legal_action_ids().")

@torch.no_grad()
def select_action(env: Any,observation: torch.Tensor,player_id: int,actor: nn.Module,deterministic: bool = False,legal_action_ids: Optional[List[int]] = None,) -> Tuple[int, float, List[int]]:
    """
    returns:
      action_idx: int
      logp: float, distribution log prob of the selected action
      legal_actions: List[int], the legal actions for PPO update to recompute logp_new
    """
    if legal_action_ids is None:
        legal_actions = _extract_legal_actions_from_env(env, player_id)
    else:
        legal_actions = [int(a) for a in legal_action_ids]

    if len(legal_actions) == 0:
        raise RuntimeError("No legal actions.")

    obs_t = observation
    if obs_t.dim() != 1:
        obs_t = obs_t.view(-1)

    logits = actor(obs_t)
    if logits.dim() != 1:
        logits = logits.view(-1)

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
    """
    computes:
    - logp_new: log prob of act_b under actor(obs_b) restricted to legal_list
    - entropy: entropy of actor(obs_b) restricted to legal_list
    """
    bsz = obs_b.shape[0]
    logits_b = actor(obs_b)

    logp_new = torch.empty(bsz, device=obs_b.device, dtype=torch.float32)
    entropy = torch.empty(bsz, device=obs_b.device, dtype=torch.float32)

    for i in range(bsz):
        legal_actions = [int(a) for a in legal_list[i]]
        if len(legal_actions) == 0:
            raise RuntimeError(f"Empty legal_actions at batch index {i}")

        legal_idx = torch.tensor(legal_actions, dtype=torch.long, device=obs_b.device)
        legal_logits = logits_b[i].index_select(0, legal_idx)
        dist = torch.distributions.Categorical(logits=legal_logits)

        a = int(act_b[i].item())
        try:
            k = legal_actions.index(a)
        except ValueError as exc:
            raise ValueError(f"Recorded action {a} is not in legal_actions={legal_actions}") from exc

        logp_new[i] = dist.log_prob(torch.tensor(k, device=obs_b.device))
        entropy[i] = dist.entropy()

    return logp_new, entropy


# ------------------------------- GAE -------------------------------

def compute_gae_by_player(rewards: torch.Tensor,values: torch.Tensor,dones: torch.Tensor,pids: torch.Tensor,gamma: float,lam: float,) -> Tuple[torch.Tensor, torch.Tensor]:
    T = rewards.shape[0]
    advantages = torch.zeros(T, device=rewards.device, dtype=torch.float32)

    for pid in torch.unique(pids).tolist():
        idx = torch.where(pids == int(pid))[0]

        gae = torch.tensor(0.0, device=rewards.device)
        next_v = torch.tensor(0.0, device=rewards.device)

        for k in reversed(range(idx.numel())):
            t = idx[k]

            if dones[t] > 0.5:
                gae = torch.tensor(0.0, device=rewards.device)
                next_v = torch.tensor(0.0, device=rewards.device)

            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_v * non_terminal - values[t]
            gae = delta + gamma * lam * non_terminal * gae

            advantages[t] = gae
            next_v = values[t]

    returns = advantages + values
    return advantages, returns

# ------------------------------- Config -------------------------------

@dataclass
class PPOConfig:
    # rollout
    target_steps_per_update: int = 2048

    # PPO
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 2
    minibatch_size: int = 512

    # loss weights
    ent_coef: float = 0.05
    vf_coef: float = 0.25

    # optim
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    max_grad_norm: float = 0.5

    # reward
    payoff_scale: float = 0.01

# ------------------------------- Trainer -------------------------------

class PPOTrainer:
    def __init__(self,env: Any,actor: Actor,critic: Critic,cfg: PPOConfig,device: Optional[str] = None,):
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
        Collect steps from the environment until we have collected target_steps_per_update steps.

        Poker_env.reset():
          obs, legal_action_ids, player_id, state

        Poker_env.step(action_id):
          StepOutput(obs, legal_action_ids, player_id, state, done, payoffs)

        reward:
          Except for the last step of each episode, the reward is 0. The final payoff is only returned at the end of the episode.
          episode terminal would return env.payoffs to each player's last action.
        """
        cfg = self.cfg
        env = self.env

        obs_np, legal_action_ids, pid, _ = env.reset()
        last_idx: List[int] = [-1] * int(env.num_players)

        buffer_obs: List[np.ndarray] = []
        buffer_act: List[int] = []
        buffer_logp: List[float] = []
        buffer_value: List[float] = []
        buffer_reward: List[float] = []
        buffer_done: List[float] = []
        buffer_legal: List[List[int]] = []
        buffer_pid: List[int] = []

        action_count = np.zeros(int(env.num_actions), dtype=np.int64)
        legal_action_count = np.zeros(int(env.num_actions), dtype=np.int64)

        episodes = 0
        episode_steps: List[int] = []
        cur_episode_steps = 0
        payoff_sum = np.zeros(int(env.num_players), dtype=np.float32)
        win_count = np.zeros(int(env.num_players), dtype=np.int64)

        steps = 0
        episode_done = False

        while steps < cfg.target_steps_per_update or not episode_done:
            obs_tensor = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                value = float(self.critic(obs_tensor).item())

            action_idx, logp, legal_actions = select_action(
                env=env,
                observation=obs_tensor,
                player_id=int(pid),
                actor=self.actor,
                deterministic=False,
                legal_action_ids=legal_action_ids,
            )

            step_out = env.step(action_idx)

            action_count[int(action_idx)] += 1
            for a in legal_actions:
                legal_action_count[int(a)] += 1

            buffer_obs.append(np.asarray(obs_np, dtype=np.float32))
            buffer_act.append(int(action_idx))
            buffer_logp.append(float(logp))
            buffer_value.append(float(value))
            buffer_reward.append(0.0)
            buffer_done.append(float(step_out.done))
            buffer_legal.append(legal_actions)
            buffer_pid.append(int(pid))

            idx = len(buffer_reward) - 1
            last_idx[int(pid)] = idx

            steps += 1
            cur_episode_steps += 1

            if step_out.done:
                episode_done = True
                episodes += 1
                episode_steps.append(cur_episode_steps)

                payoffs = step_out.payoffs
                if payoffs is None:
                    payoffs = env.get_payoffs()

                payoffs_np = np.asarray(payoffs, dtype=np.float32)
                payoff_sum += payoffs_np

                if payoffs_np.shape[0] != 2:
                    raise RuntimeError(f"Expected 2-player payoffs, got shape={payoffs_np.shape}")

                if payoffs_np[0] > payoffs_np[1]:
                    win_count[0] += 1
                elif payoffs_np[1] > payoffs_np[0]:
                    win_count[1] += 1

                if last_idx[0] != -1:
                    buffer_reward[last_idx[0]] += float(cfg.payoff_scale * payoffs_np[0])
                    buffer_done[last_idx[0]] = 1.0

                if last_idx[1] != -1:
                    buffer_reward[last_idx[1]] += float(cfg.payoff_scale * payoffs_np[1])
                    buffer_done[last_idx[1]] = 1.0

                if steps < cfg.target_steps_per_update:
                    obs_np, legal_action_ids, pid, _ = env.reset()
                    last_idx = [-1] * int(env.num_players)
                    cur_episode_steps = 0
                    episode_done = False
            else:
                episode_done = False
                if step_out.obs is None or step_out.legal_action_ids is None or step_out.player_id is None:
                    raise RuntimeError("step_out is not done but obs/legal_action_ids/player_id is None")

                obs_np = step_out.obs
                legal_action_ids = step_out.legal_action_ids
                pid = int(step_out.player_id)

        return {
            "obs": np.stack(buffer_obs).astype(np.float32),
            "act": np.array(buffer_act, dtype=np.int64),
            "logp": np.array(buffer_logp, dtype=np.float32),
            "val": np.array(buffer_value, dtype=np.float32),
            "rew": np.array(buffer_reward, dtype=np.float32),
            "done": np.array(buffer_done, dtype=np.float32),
            "legal": buffer_legal,
            "pid": np.array(buffer_pid, dtype=np.int64),
            "episodes": episodes,
            "avg_episode_steps": float(np.mean(episode_steps)) if episode_steps else 0.0,
            "payoff_sum": payoff_sum.tolist(),
            "win_count": win_count.tolist(),
            "action_count": action_count.tolist(),
            "legal_action_count": legal_action_count.tolist(),
        }

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        cfg = self.cfg

        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        pid = torch.as_tensor(batch["pid"], dtype=torch.long, device=self.device)
        act = torch.as_tensor(batch["act"], dtype=torch.long, device=self.device)
        logp_old = torch.as_tensor(batch["logp"], dtype=torch.float32, device=self.device)
        val_old = torch.as_tensor(batch["val"], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(batch["rew"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(batch["done"], dtype=torch.float32, device=self.device)
        legal_list: List[List[int]] = batch["legal"]

        adv, ret = compute_gae_by_player(
            rewards=rew,
            values=val_old,
            dones=done,
            pids=pid,
            gamma=cfg.gamma,
            lam=cfg.gae_lambda,
        )
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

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
                mb_legal = [legal_list[i] for i in mb.tolist()]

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

    def train(self,total_updates: int = 1000,log_every: int = 50,save_every: int = 1000,target_name: str = "poker",update_number: int = 0,file_name: Optional[str] = None,) -> None:
        action_names = [
            "fold",
            "check_call",
            "raise_half_pot",
            "raise_pot",
            "all_in",
        ]

        for upd in range(1, total_updates + 1):
            batch = self.collect_steps()
            metrics = self.update(batch)
            global_updates = int(update_number + upd)

            if save_every and (global_updates % save_every == 0):
                save_path = f"{target_name}_seed{self.env.seed}_updates{global_updates}.pt"
                if file_name:
                    save_path = os.path.join(file_name, save_path)
                self.save(save_path)
                print(f"Saved checkpoint at updates {global_updates} -> {save_path}")

            num_players = int(self.env.num_players)
            episodes = max(1, int(batch["episodes"]))

            avg_payoff_by_player = {
                f"player{i}_avg_payoff": float(batch["payoff_sum"][i]) / episodes
                for i in range(num_players)
            }
            winrate_by_player = {
                f"player{i}_winrate": float(batch["win_count"][i]) / episodes
                for i in range(num_players)
            }

            action_count = np.asarray(
                batch.get("action_count", np.zeros(int(self.env.num_actions), dtype=np.int64)),
                dtype=np.float32,
            )
            legal_action_count = np.asarray(
                batch.get("legal_action_count", np.zeros(int(self.env.num_actions), dtype=np.int64)),
                dtype=np.float32,
            )

            total_actions = max(1.0, float(np.sum(action_count)))

            action_rates = {}
            for action_id, action_name in enumerate(action_names):
                if action_id < action_count.shape[0]:
                    action_rates[f"{action_name}_rate"] = float(action_count[action_id]) / total_actions
                else:
                    action_rates[f"{action_name}_rate"] = 0.0

            all_in_id = 4
            all_in_legal_count = (
                float(legal_action_count[all_in_id])
                if all_in_id < legal_action_count.shape[0]
                else 0.0
            )

            action_rates["all_in_given_legal_rate"] = (
                float(action_count[all_in_id]) / all_in_legal_count
                if all_in_legal_count > 0.0 and all_in_id < action_count.shape[0]
                else 0.0
            )

            state = {
                "updates": global_updates,
                "policy_loss": metrics["policy_loss"],
                "value_loss": metrics["value_loss"],
                "entropy": metrics["entropy"],
                "approx_kl": metrics["approx_kl"],
                "clip_frac": metrics["clip_frac"],
                "episodes": batch["episodes"],
                "avg_episode_steps": batch["avg_episode_steps"],
                **avg_payoff_by_player,
                **winrate_by_player,
                **action_rates,
            }

            if log_every and (global_updates % log_every == 0):
                payoff_msg = " ".join(
                    f"p{i}_payoff={state[f'player{i}_avg_payoff']:.4f}"
                    for i in range(num_players)
                )
                winrate_msg = " ".join(
                    f"p{i}_winrate={state[f'player{i}_winrate']:.3f}"
                    for i in range(num_players)
                )

                print(
                    f"[updates {global_updates}] "
                    f"policy_loss={state['policy_loss']:.4f} "
                    f"value_loss={state['value_loss']:.4f} "
                    f"entropy={state['entropy']:.4f} "
                    f"kl={state['approx_kl']:.6f} "
                    f"episodes={state['episodes']} "
                    f"avg_steps={state['avg_episode_steps']:.2f} "
                    f"{payoff_msg} "
                    f"{winrate_msg} "
                    f"fold={state['fold_rate']:.3f} "
                    f"call={state['check_call_rate']:.3f} "
                    f"half={state['raise_half_pot_rate']:.3f} "
                    f"pot={state['raise_pot_rate']:.3f} "
                    f"all_in={state['all_in_rate']:.3f} "
                    f"all_in_legal={state['all_in_given_legal_rate']:.3f}"
                )

            save_json_path = f"{target_name}_training_stats.json"
            if file_name:
                save_json_path = os.path.join(file_name, save_json_path)
            os.makedirs(os.path.dirname(save_json_path) or ".", exist_ok=True)

            if os.path.exists(save_json_path):
                with open(save_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = []

            data.append(state)
            with open(save_json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optim_state_dict": self.actor_optim.state_dict(),
                "critic_optim_state_dict": self.critic_optim.state_dict(),
                "cfg": vars(self.cfg),
                "obs_mode": self.actor.obs_mode,
                "obs_dim": self.actor.obs_dim,
                "act_dim": self.actor.act_dim,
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

# ------------------------------- Evaluation helpers -------------------------------

PolicyFn = Callable[[Any, torch.Tensor, int, List[int], bool], int]

@torch.no_grad()
def make_policy_from_actor(actor: nn.Module, device: torch.device) -> PolicyFn:
    actor.eval()

    def _policy(
        env: Any,
        obs_tensor: torch.Tensor,
        player_id: int,
        legal_action_ids: List[int],
        deterministic: bool,
    ) -> int:
        obs_tensor = obs_tensor.to(device)
        if obs_tensor.dim() != 1:
            obs_tensor = obs_tensor.view(-1)

        action_idx, _, _ = select_action(
            env=env,
            observation=obs_tensor,
            player_id=player_id,
            actor=actor,
            deterministic=deterministic,
            legal_action_ids=legal_action_ids,
        )
        return int(action_idx)

    return _policy

def run_one_episode(env: Any,policies_by_seat: List[PolicyFn],deterministic: bool = False,device: Optional[torch.device] = None,) -> np.ndarray:
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    obs_np, legal_action_ids, pid, _ = env.reset()

    while True:
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        action_idx = policies_by_seat[int(pid)](
            env,
            obs_t,
            int(pid),
            legal_action_ids,
            deterministic,
        )

        step_out = env.step(action_idx)
        if step_out.done:
            payoffs = step_out.payoffs
            if payoffs is None:
                payoffs = env.get_payoffs()
            return np.asarray(payoffs, dtype=np.float32)

        if step_out.obs is None or step_out.legal_action_ids is None or step_out.player_id is None:
            raise RuntimeError("step_out is not done but obs/legal_action_ids/player_id is None")

        obs_np = step_out.obs
        legal_action_ids = step_out.legal_action_ids
        pid = int(step_out.player_id)

def evaluate_gap(env_factory: Callable[[int], Any],shared_policy: PolicyFn,br_policy: PolicyFn,br_seat: int,num_episodes: int = 200,base_seed: int = 0,deterministic: bool = False,device: Optional[torch.device] = None,) -> Dict[str, float]:
    """
    baseline: all seats use shared_policy
    BR-eval: br_seat uses br_policy, other seats use shared_policy
    """
    if device is None:
        device = torch.device("cpu")

    base_payoffs: List[float] = []
    br_payoffs: List[float] = []

    for k in range(num_episodes):
        seed = int(base_seed + k)

        env_base = env_factory(seed)
        base_policies = [shared_policy for _ in range(int(env_base.num_players))]
        U_base = run_one_episode(env_base, base_policies, deterministic=deterministic, device=device)

        env_br = env_factory(seed)
        br_policies = [shared_policy for _ in range(int(env_br.num_players))]
        br_policies[int(br_seat)] = br_policy
        U_br = run_one_episode(env_br, br_policies, deterministic=deterministic, device=device)

        base_payoffs.append(float(U_base[int(br_seat)]))
        br_payoffs.append(float(U_br[int(br_seat)]))

    U_base_mean = float(np.mean(base_payoffs))
    U_br_mean = float(np.mean(br_payoffs))

    return {
        "U_base": U_base_mean,
        "U_br": U_br_mean,
        "gap": U_br_mean - U_base_mean,
    }

# ------------------------------- Builders / main -------------------------------

def make_env(seed: int = 42, obs_mode: str = "visible", init_stack: float = 100.0) -> Any:
    from Poker_env import TexasHoldemObsWrapper

    return TexasHoldemObsWrapper(seed=seed, obs_mode=obs_mode, init_stack=init_stack)

def build_actor_critic(env: Any,obs_mode: Optional[str] = None,hidden: Sequence[int] = (256,),card_embed_dim: int = 64,) -> Tuple[Actor, Critic]:
    if obs_mode is None:
        obs_mode = str(getattr(env, "obs_mode", "visible"))

    obs_mode = normalize_obs_mode(obs_mode)

    # Keep the network capacity identical between visible and knowledge.
    # The experiment should compare observation information, not model size.
    card_embed_dim = 64

    layout = get_poker_obs_layout(obs_mode)
    act_dim = int(getattr(env, "num_actions", ACTION_DIM))

    actor = Actor(
        obs_dim=layout.obs_dim,
        act_dim=act_dim,
        obs_mode=obs_mode,
        hidden=hidden,
        card_embed_dim=card_embed_dim,
    )
    critic = Critic(
        obs_dim=layout.obs_dim,
        obs_mode=obs_mode,
        hidden=hidden,
        card_embed_dim=card_embed_dim,
    )
    return actor, critic

def model_smoke_test() -> None:
    for obs_mode, layout in POKER_OBS_LAYOUTS.items():
        actor = Actor(obs_mode=obs_mode, act_dim=ACTION_DIM)
        critic = Critic(obs_mode=obs_mode)

        obs = torch.zeros(layout.obs_dim, dtype=torch.float32)
        logits = actor(obs)
        value = critic(obs)

        legal = [0, 1, 3]
        action_idx, logp, legal_actions = select_action(
            env=None,
            observation=obs,
            player_id=0,
            actor=actor,
            deterministic=False,
            legal_action_ids=legal,
        )

        obs_b = torch.zeros(4, layout.obs_dim, dtype=torch.float32)
        act_b = torch.tensor([legal[0], legal[1], legal[2], legal[0]], dtype=torch.long)
        legal_b = [legal for _ in range(4)]
        logp_b, ent_b = logp_entropy_with_legal(actor, obs_b, act_b, legal_b)

        assert logits.shape == (ACTION_DIM,)
        assert value.shape == ()
        assert int(action_idx) in legal
        assert isinstance(float(logp), float)
        assert legal_actions == legal
        assert logp_b.shape == (4,)
        assert ent_b.shape == (4,)

        print(
            f"[model-smoke] obs_mode={obs_mode} "
            f"logits={tuple(logits.shape)} value={tuple(value.shape)} action={action_idx}"
        )

def env_smoke_test(seed: int = 42, obs_mode: str = "visible") -> None:
    env = make_env(seed=seed, obs_mode=obs_mode)
    actor, critic = build_actor_critic(env, obs_mode=obs_mode)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    actor.to(device)
    critic.to(device)

    policy = make_policy_from_actor(actor, device=device)
    payoffs = run_one_episode(
        env=env,
        policies_by_seat=[policy for _ in range(int(env.num_players))],
        deterministic=False,
        device=device,
    )

    print(f"[env-smoke] obs_mode={obs_mode} payoffs={payoffs.tolist()}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs-mode", type=str, default="visible", choices=["visible", "knowledge"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--target-name", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="./poker_models")
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--start-update", type=int, default=0)
    parser.add_argument("--model-smoke", action="store_true")
    parser.add_argument("--env-smoke", action="store_true")
    args = parser.parse_args()
    args.obs_mode = normalize_obs_mode(args.obs_mode)

    if args.model_smoke:
        model_smoke_test()
        return

    if args.env_smoke:
        env_smoke_test(seed=args.seed, obs_mode=args.obs_mode)
        return

    if args.updates <= 0:
        print("Nothing to train. Use --model-smoke, --env-smoke, or set --updates > 0.")
        return

    env = make_env(seed=args.seed, obs_mode=args.obs_mode)
    actor, critic = build_actor_critic(env, obs_mode=args.obs_mode)

    cfg = PPOConfig(
        target_steps_per_update=args.steps,
        ppo_epochs=args.epochs,
        minibatch_size=args.minibatch,
    )

    trainer = PPOTrainer(env=env, actor=actor, critic=critic, cfg=cfg, device=args.device)

    if args.load is not None:
        print(f"Loading checkpoint: {args.load}")
        trainer.load(args.load)

    target_name = args.target_name
    if target_name is None:
        target_name = f"poker_{args.obs_mode}"

    trainer.train(
        total_updates=args.updates,
        log_every=args.log_every,
        save_every=args.save_every,
        target_name=target_name,
        update_number=args.start_update,
        file_name=args.out_dir,
    )

if __name__ == "__main__":
    main()
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import rlcard

RANKS = "23456789TJQKA"
RANK2IDX: Dict[str, int] = {r: i for i, r in enumerate(RANKS)}
SUITS = "CSDH"

CARD2IDX: Dict[str, int] = {}
_idx = 0
for s in SUITS:
    for r in RANKS:
        CARD2IDX[f"{s}{r}"] = _idx
        _idx += 1

STAGE_NAMES = ["PREFLOP", "FLOP", "TURN", "RIVER"]

ACTION_DIM = 5   # FOLD, CHECK_CALL, RAISE_HALF_POT, RAISE_POT, ALL_IN
HISTORY_LEN = 3  # lastest 3 actions
VISIBLE_OBS_DIM = 129
KNOWLEDGE_OBS_DIM = 161

def encode_cards_52(cards: List[str]) -> np.ndarray:
    """encode cards to 52-dim one-hot vector"""
    vec = np.zeros(52, dtype=np.float32)
    for c in cards:
        if c in CARD2IDX:
            vec[CARD2IDX[c]] = 1.0
    return vec


def encode_stage(stage_obj: Any) -> np.ndarray:
    """encode stage to 4-dim one-hot vector"""
    vec = np.zeros(4, dtype=np.float32)
    if hasattr(stage_obj, "name"):
        name = str(stage_obj.name).upper()
    else:
        name = str(stage_obj).upper()

    for i, stage_name in enumerate(STAGE_NAMES):
        if stage_name in name:
            vec[i] = 1.0
            return vec
    raise ValueError(f"Unknown stage: {stage_obj}")

def safe_float(x: Any) -> float:
    return float(np.asarray(x).item()) if isinstance(x, np.generic) else float(x)

def normalize(x: float, scale: float) -> float:
    if scale == 0:
        return 0.0
    return float(x) / float(scale)

def hand_is_pair(hand: List[str]) -> float:
    """Check if the hand is a pair (two cards of the same rank)."""
    if len(hand) != 2:
        raise ValueError(f"hand_is_pair expects exactly 2 cards, got {len(hand)}")
    return 1.0 if hand[0][1] == hand[1][1] else 0.0

def hand_is_suited(hand: List[str]) -> float:
    """Check if the hand is suited (two cards of the same suit)."""
    if len(hand) != 2:
        raise ValueError(f"hand_is_suited expects exactly 2 cards, got {len(hand)}")
    return 1.0 if hand[0][0] == hand[1][0] else 0.0

def best_hand_category_flags(cards: List[str]) -> np.ndarray:
    """Check the category of the best hand (Straight Flush, Four of a Kind, Full House, Flush, Straight, Three of a Kind, Two Pair, One Pair, High Card)"""
    if len(cards) == 0:
        raise ValueError("best_hand_category_flags requires at least 1 card")

    rank_counts = np.zeros(13, dtype=np.int32)
    suit_to_ranks = {s: [] for s in SUITS}

    for c in cards:
        suit = c[0]
        rank = c[1]
        rank_idx = RANK2IDX[rank]
        rank_counts[rank_idx] += 1
        suit_to_ranks[suit].append(rank_idx)

    # 5 cards of the same suit (flush)
    has_flush = any(len(ranks) >= 5 for ranks in suit_to_ranks.values())

    rank_present = [cnt > 0 for cnt in rank_counts]
    rank_present_ext = [rank_present[-1]] + rank_present
    
    # 5 consecutive ranks (straight)
    has_straight = False
    for i in range(10):
        if all(rank_present_ext[i:i + 5]):
            has_straight = True
            break

    # 5 cards of the same suit with consecutive ranks (straight flush)
    has_straight_flush = False
    for ranks in suit_to_ranks.values():
        if len(ranks) >= 5:
            x = sorted(set(ranks))
            if 12 in x:   # A, 2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A
                x = [-1] + x

            for i in range(len(x) - 4):
                if x[i] + 4 == x[i + 4]:
                    has_straight_flush = True
                    break
        if has_straight_flush:
            break

    # 2 cards of the same rank (pair)
    n_pairs = sum(cnt >= 2 for cnt in rank_counts)
    # 4 cards of the same rank (four of a kind)
    has_four = any(cnt >= 4 for cnt in rank_counts)
    # 3 cards of the same rank (three of a kind)
    has_three = any(cnt >= 3 for cnt in rank_counts)
    # 3 cards of the same rank + 2 cards of the same rank (full house)
    has_full_house = (has_three and n_pairs >= 2) or sum(cnt >= 3 for cnt in rank_counts) >= 2
    # 2 cards of the same rank (two pair)
    has_two_pair = n_pairs >= 2
    # 2 cards of the same rank (one pair)
    has_one_pair = n_pairs >= 1

    return np.array([
        float(has_straight_flush),
        float(has_four),
        float(has_full_house),
        float(has_flush),
        float(has_straight),
        float(has_three),
        float(has_two_pair),
        float(has_one_pair),
        1.0,
    ], dtype=np.float32)


def best_hand_category_index(cards: List[str]) -> float:
    """Get the index of the best hand category"""
    flags = best_hand_category_flags(cards)

    if flags[0] == 1:
        idx = 8
    elif flags[1] == 1:
        idx = 7
    elif flags[2] == 1:
        idx = 6
    elif flags[3] == 1:
        idx = 5
    elif flags[4] == 1:
        idx = 4
    elif flags[5] == 1:
        idx = 3
    elif flags[6] == 1:
        idx = 2
    elif flags[7] == 1:
        idx = 1
    else:
        idx = 0

    return float(idx) / 8.0

def board_is_paired(public_cards: List[str]) -> float:
    """Check if there are two or more cards of the same rank in the public cards"""
    if len(public_cards) < 2:
        return 0.0
    ranks = [c[1] for c in public_cards]
    return 1.0 if len(set(ranks)) < len(ranks) else 0.0

def board_is_trips(public_cards: List[str]) -> float:
    """Check if there are three or more cards of the same rank in the public cards"""
    if len(public_cards) < 3:
        return 0.0
    rank_counts: Dict[str, int] = {}
    for c in public_cards:
        r = c[1]
        rank_counts[r] = rank_counts.get(r, 0) + 1
    return 1.0 if any(v >= 3 for v in rank_counts.values()) else 0.0


def board_two_suited_or_more(public_cards: List[str]) -> float:
    """Check if there are two or more cards of the same suit in the public cards"""
    if len(public_cards) < 2:
        return 0.0
    suit_counts: Dict[str, int] = {}
    for c in public_cards:
        s = c[0]
        suit_counts[s] = suit_counts.get(s, 0) + 1
    return 1.0 if any(v >= 2 for v in suit_counts.values()) else 0.0


def board_three_to_straight(public_cards: List[str]) -> float:
    """Check if there are three or more consecutive ranks in the public cards"""
    if len(public_cards) < 3:
        return 0.0

    ranks = sorted(set(RANK2IDX[c[1]] for c in public_cards))
    if 12 in ranks:
        ranks = sorted(set(ranks + [-1]))

    for i in range(len(ranks) - 2):
        if ranks[i + 2] - ranks[i] == 2:
            return 1.0
    return 0.0


def encode_action_id(action_id: int) -> np.ndarray:
    """Encode action ID"""
    vec = np.zeros(ACTION_DIM, dtype=np.float32)
    if 0 <= action_id < ACTION_DIM:
        vec[action_id] = 1.0
        return vec
    raise ValueError(f"Unknown action_id: {action_id}")

def encode_actor_relative(actor_id: int, player_id: int) -> np.ndarray:
    """Encode relative player position"""
    if actor_id == player_id:
        return np.array([1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 1.0], dtype=np.float32)

def build_action_history_features(action_history: List[Dict[str, float]],player_id: int,history_len: int = HISTORY_LEN,init_stack: float = 100.0,) -> np.ndarray:
    """Create a feature vector for the last `history_len` actions in the hand."""
    feat_dim_per_event = 2 + ACTION_DIM + 1
    out = np.zeros(history_len * feat_dim_per_event, dtype=np.float32)

    # Put the lastest action ahead: t-1, t-2, t-3
    recent = list(reversed(action_history[-history_len:]))

    for i, ev in enumerate(recent):
        idx = i * feat_dim_per_event
        # actor relative to player_id, action one-hot, amount normalized
        out[idx:idx + 2] = encode_actor_relative(int(ev["actor"]), player_id)
        out[idx + 2:idx + 2 + ACTION_DIM] = encode_action_id(int(ev["action_id"]))
        out[idx + 2 + ACTION_DIM] = normalize(float(ev["amount"]), init_stack)

    return out

def build_visible_obs(raw_obs: Dict[str, Any],player_id: int,init_stack: float = 100.0,) -> np.ndarray:
    """
    Visible observation.
    Only contains information that can be directly seen or calculated from the current screen.
    hand (52), visible (52), stage (4), number of public cards (1), my bet/remaining chips (2), opponent bet/remaining chips (2), hand summary (2), public card features (4), hand type (9), best hand type (1) = 129
    """
    hand = list(raw_obs["hand"])
    public_cards = list(raw_obs["public_cards"])
    visible_cards = hand + public_cards

    all_chips = list(raw_obs["all_chips"])
    stakes = list(raw_obs["stakes"])

    # Our bet amount
    my_commit = safe_float(all_chips[player_id])
    opp_commit = safe_float(all_chips[1 - player_id])
    # Our remaining chips
    my_stack = safe_float(stakes[player_id])
    opp_stack = safe_float(stakes[1 - player_id])
    # Private cards
    private_cards_52 = encode_cards_52(hand)
    # Visible cards (private cards + public cards)
    visible_cards_52 = encode_cards_52(visible_cards)
    # Stage of the hand
    stage_vec = encode_stage(raw_obs["stage"])
    # Number of public cards
    public_count = np.array([len(public_cards) / 5.0], dtype=np.float32)

    # Our bet amount (normalized) + Our remaining chips (normalized)
    my_commit_stack = np.array([
        normalize(my_commit, init_stack),
        normalize(my_stack, init_stack),
    ], dtype=np.float32)

    # Opponent's bet amount (normalized) + Opponent's remaining chips (normalized)
    opp_commit_stack = np.array([
        normalize(opp_commit, init_stack),
        normalize(opp_stack, init_stack),
    ], dtype=np.float32)

    # Hand summary: whether the hand is suited or a pair
    hand_summary = np.array([
        hand_is_suited(hand),
        hand_is_pair(hand),
    ], dtype=np.float32)

    # Public card features (whether there are pairs, trips, flushes, straights, etc.)
    board_texture = np.array([
        board_is_paired(public_cards),
        board_is_trips(public_cards),
        board_two_suited_or_more(public_cards),
        board_three_to_straight(public_cards),
    ], dtype=np.float32)

    # Hand type (boolean values)
    hand_type_flags = best_hand_category_flags(visible_cards)

    # Best hand type (normalized)
    best_hand_type = np.array([best_hand_category_index(visible_cards)], dtype=np.float32)

    features = np.concatenate([
        private_cards_52,
        visible_cards_52,
        stage_vec,
        public_count,
        my_commit_stack,
        opp_commit_stack,
        hand_summary,
        board_texture,
        hand_type_flags,
        best_hand_type,
    ]).astype(np.float32)

    return features

def build_knowledge_obs(raw_obs: Dict[str, Any],player_id: int,action_history: List[Dict[str, float]],action_summary_counts: np.ndarray | None = None,init_stack: float = 100.0,) -> np.ndarray:
    """
    Knowledge observation.
    Based on visible observation, additionally includes "accumulated action memory" for the current hand.
    """
    flat_visible_obs = build_visible_obs(
        raw_obs=raw_obs,
        player_id=player_id,
        init_stack=init_stack,
    )

    all_chips = list(raw_obs["all_chips"])
    stakes = list(raw_obs["stakes"])

    my_commit = safe_float(all_chips[player_id])
    opp_commit = safe_float(all_chips[1 - player_id])
    my_stack = safe_float(stakes[player_id])
    opp_stack = safe_float(stakes[1 - player_id])

    # Most recent public action memory: HISTORY_LEN * (actor_is_me/opp + action_onehot_5 + amount) = 3 * 8 = 24
    history_feat = build_action_history_features(
        action_history=action_history,
        player_id=player_id,
        history_len=HISTORY_LEN,
        init_stack=init_stack,
    )

    contribution_memory = np.array([
        normalize(my_commit - opp_commit, init_stack),
        normalize(my_stack - opp_stack, init_stack),
    ], dtype=np.float32)

    # pot dynamics: relative size of the pot and effective stack pressure.
    pot = my_commit + opp_commit
    effective_stack = max(1.0, min(my_stack, opp_stack))
    pot_dynamics = np.array([
        normalize(pot, init_stack),
        pot / effective_stack,
    ], dtype=np.float32)

    if action_summary_counts is not None:
        my_action_count = float(action_summary_counts[int(player_id), 0])
        opp_action_count = float(action_summary_counts[int(1 - player_id), 0])
        my_aggressive_count = float(action_summary_counts[int(player_id), 1])
        opp_aggressive_count = float(action_summary_counts[int(1 - player_id), 1])
    else:
        raise NotImplementedError("action_summary_counts is required")

    action_summary = np.array([
        normalize(my_action_count, 10.0),
        normalize(opp_action_count, 10.0),
        normalize(my_aggressive_count, 10.0),
        normalize(opp_aggressive_count, 10.0),
    ], dtype=np.float32)

    features = np.concatenate([
        flat_visible_obs,
        history_feat,
        contribution_memory,
        pot_dynamics,
        action_summary,
    ]).astype(np.float32)

    return features

def _card_to_str(card: Any) -> str:
    if isinstance(card, str):
        return card
    if hasattr(card, "get_index"):
        return card.get_index()
    return str(card)

def _extract_remaining_deck_cards(game: Any) -> List[str]:
    dealer = game.dealer
    deck_obj = dealer.deck

    if isinstance(deck_obj, list):
        return [_card_to_str(c) for c in deck_obj]

    if hasattr(deck_obj, "cards"):
        return [_card_to_str(c) for c in deck_obj.cards]

    raise TypeError(f"Unsupported deck structure: {type(deck_obj)}")


@dataclass
class StepOutput:
    obs: np.ndarray | None
    legal_action_ids: List[int] | None
    player_id: int | None
    state: Dict[str, Any] | None
    done: bool
    payoffs: List[float] | None


class TexasHoldemObsWrapper:
    def __init__(
        self,
        env_id: str = "no-limit-holdem",
        seed: int = 42,
        obs_mode: str = "visible",
        init_stack: float = 100.0,
    ):
        self.env_id = env_id
        self.seed = int(seed)
        self.obs_mode = self._normalize_obs_mode(obs_mode)
        self.init_stack = float(init_stack)

        self.env = rlcard.make(self.env_id, config={"seed": self.seed})
        self.num_players = self.env.num_players
        self.num_actions = self.env.num_actions
        self.action_history: List[Dict[str, float]] = []
        self.action_summary_counts = np.zeros((self.num_players, 2), dtype=np.float32)

        if self.num_players != 2:
            raise ValueError(
                f"This wrapper is designed for 2-player games only, but env.num_players = {self.num_players}"
            )

    @staticmethod
    def _normalize_obs_mode(obs_mode: str) -> str:
        """Normalize observation mode names.

        New names:
          visible   : current visible state
          knowledge : visible state + within-hand memory

        Old aliases are preserved for compatibility:
          flat       -> visible
          structured -> knowledge
        """
        if obs_mode == "flat":
            return "visible"
        if obs_mode == "structured":
            return "knowledge"
        if obs_mode in ("visible", "knowledge"):
            return obs_mode
        raise ValueError(f"Unknown obs_mode={obs_mode}. Expected visible/knowledge "f"or aliases flat/structured.")

    def _build_obs(self, state: Dict[str, Any], player_id: int) -> np.ndarray:
        raw_obs = state["raw_obs"]

        if self.obs_mode == "visible":
            return build_visible_obs(raw_obs, player_id=player_id, init_stack=self.init_stack)
        if self.obs_mode == "knowledge":
            return build_knowledge_obs(
                raw_obs,
                player_id=player_id,
                action_history=self.action_history,
                action_summary_counts=self.action_summary_counts,
                init_stack=self.init_stack,
            )
        raise ValueError(f"Unknown obs_mode: {self.obs_mode}")

    def _extract_legal_action_ids(self, state: Dict[str, Any]) -> List[int]:
        legal_actions = state["legal_actions"]

        if isinstance(legal_actions, dict):
            return list(legal_actions.keys())
        if isinstance(legal_actions, list):
            return list(legal_actions)

        raise TypeError(f"Unsupported legal_actions type: {type(legal_actions)}")

    def reset(self) -> Tuple[np.ndarray, List[int], int, Dict[str, Any]]:
        self.action_history = []
        self.action_summary_counts = np.zeros((self.num_players, 2), dtype=np.float32)
        state, player_id = self.env.reset()
        obs = self._build_obs(state, player_id)
        legal_action_ids = self._extract_legal_action_ids(state)
        return obs, legal_action_ids, player_id, state

    def step(self, action_id: int) -> StepOutput:
        """Return obs, legal_action_ids, player_id, state, done, payoffs"""
        current_player = self.env.get_player_id()
        current_state = self.env.get_state(current_player)
        current_raw_obs = current_state["raw_obs"]

        before_commit = safe_float(current_raw_obs["all_chips"][current_player])

        self.env.step(action_id)

        after_commit = float(self.env.game.players[current_player].in_chips)
        amount = max(0.0, after_commit - before_commit)

        self.action_history.append({
            "actor": float(current_player),
            "action_id": float(action_id),
            "amount": float(amount),
        })

        self.action_summary_counts[int(current_player), 0] += 1.0
        if int(action_id) in (2, 3, 4):  # raise_half_pot, raise_pot, all_in
            self.action_summary_counts[int(current_player), 1] += 1.0

        done = self.env.is_over()

        if done:
            payoffs = self.env.get_payoffs()
            return StepOutput(
                obs=None,
                legal_action_ids=None,
                player_id=None,
                state=None,
                done=True,
                payoffs=payoffs,
            )

        next_player = self.env.get_player_id()
        next_state = self.env.get_state(next_player)
        next_obs = self._build_obs(next_state, next_player)
        next_legal = self._extract_legal_action_ids(next_state)

        return StepOutput(
            obs=next_obs,
            legal_action_ids=next_legal,
            player_id=next_player,
            state=next_state,
            done=False,
            payoffs=None,
        )

    def get_payoffs(self) -> List[float]:
        return self.env.get_payoffs()

    def get_full_deck_partition(self) -> Dict[str, List[str]]:
        game = self.env.game

        player_hands: List[str] = []
        for p in game.players:
            player_hands.extend([_card_to_str(c) for c in p.hand])

        public_cards = [_card_to_str(c) for c in game.public_cards]
        remaining_deck = _extract_remaining_deck_cards(game)

        return {
            "player_hands": player_hands,
            "public_cards": public_cards,
            "remaining_deck": remaining_deck,
        }
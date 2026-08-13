from __future__ import annotations

import random
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pytag.pyTAG import MultiAgentPyTAG


PYTAG_LOVELETTER_ACTIONS = {
    0:  "guard -> player -1 -> none",
    1:  "guard -> player -1 -> guard",
    2:  "guard -> player -1 -> priest",
    3:  "guard -> player -1 -> baron",
    4:  "guard -> player -1 -> handmaid",
    5:  "guard -> player -1 -> prince",
    6:  "guard -> player -1 -> king",
    7:  "guard -> player -1 -> countess",
    8:  "guard -> player -1 -> princess",

    9:  "guard -> player0 -> none",
    10: "guard -> player0 -> guard",
    11: "guard -> player0 -> priest",
    12: "guard -> player0 -> baron",
    13: "guard -> player0 -> handmaid",
    14: "guard -> player0 -> prince",
    15: "guard -> player0 -> king",
    16: "guard -> player0 -> countess",
    17: "guard -> player0 -> princess",

    18: "guard -> player1 -> none",
    19: "guard -> player1 -> guard",
    20: "guard -> player1 -> priest",
    21: "guard -> player1 -> baron",
    22: "guard -> player1 -> handmaid",
    23: "guard -> player1 -> prince",
    24: "guard -> player1 -> king",
    25: "guard -> player1 -> countess",
    26: "guard -> player1 -> princess",

    27: "guard -> player2 -> none",
    28: "guard -> player2 -> guard",
    29: "guard -> player2 -> priest",
    30: "guard -> player2 -> baron",
    31: "guard -> player2 -> handmaid",
    32: "guard -> player2 -> prince",
    33: "guard -> player2 -> king",
    34: "guard -> player2 -> countess",
    35: "guard -> player2 -> princess",

    36: "guard -> player3 -> none",
    37: "guard -> player3 -> guard",
    38: "guard -> player3 -> priest",
    39: "guard -> player3 -> baron",
    40: "guard -> player3 -> handmaid",
    41: "guard -> player3 -> prince",
    42: "guard -> player3 -> king",
    43: "guard -> player3 -> countess",
    44: "guard -> player3 -> princess",

    45: "priest -> player -1",
    46: "priest -> player0",
    47: "priest -> player1",
    48: "priest -> player2",
    49: "priest -> player3",

    50: "baron -> player -1",
    51: "baron -> player0",
    52: "baron -> player1",
    53: "baron -> player2",
    54: "baron -> player3",

    55: "handmaid",

    56: "prince -> player -1",
    57: "prince -> player0",
    58: "prince -> player1",
    59: "prince -> player2",
    60: "prince -> player3",

    61: "king -> player -1",
    62: "king -> player0",
    63: "king -> player1",
    64: "king -> player2",
    65: "king -> player3",

    66: "countess",
    67: "princess",
}

RAW_LOVELETTER_FEATURE_NAMES = [
    "CARDS",
    "AFFECTION",
    "COUNTESS",
    "BARON",
    "GUARD",
    "HANDMAID",
    "KING",
    "PRIEST",
    "PRINCE",
    "PRINCESS",
    "HIDDEN",
    "ADVANTAGE",
]

PLAYER_METHODS = ["getPlayerID"]
TARGET_METHODS = ["getTargetPlayer"]
CARD_METHODS = ["getCardType"]
ANNOUNCE_METHODS = ["getTargetCardType"]

class PyTAGLetterEnv:
    """The environment wrapper for Love Letter using PyTAG."""

    def __init__(self,n_players: int = 3,seed: Optional[int] = None,verbose: bool = False,agent_ids: Optional[List[str]] = None,):

        self.n_players = int(n_players)
        self.verbose = bool(verbose)

        if self.n_players not in (2, 3, 4):
            raise ValueError("LoveLetter in this wrapper supports 2/3/4 players only.")

        if seed is None:
            self.seed = random.randint(0, 114514)
        else:
            self.seed = int(seed)

        self._rng = random.Random(self.seed)

        self.letters_init: Dict[str, int] = {
            "Guard": 5,
            "Priest": 2,
            "Baron": 2,
            "Handmaid": 2,
            "Prince": 2,
            "King": 1,
            "Countess": 1,
            "Princess": 1,
        }
        self.letters_score: Dict[str, int] = {
            "Guard": 1,
            "Priest": 2,
            "Baron": 3,
            "Handmaid": 4,
            "Prince": 5,
            "King": 6,
            "Countess": 7,
            "Princess": 8,
        }
        self.letters_name: Dict[int, str] = {v: k for k, v in self.letters_score.items()}
        self.letters_name_order = ["Guard", "Priest", "Baron", "Handmaid", "Prince", "King", "Countess", "Princess"]

        if self.n_players == 2:
            self.tokens_to_win = 7
        elif self.n_players == 3:
            self.tokens_to_win = 5
        elif self.n_players == 4:
            self.tokens_to_win = 4
        else:
            raise ValueError("Unsupported number of players")

        if agent_ids is None:
            agent_ids = ["python"] * self.n_players
        if len(agent_ids) != self.n_players:
            raise ValueError(f"agent_ids length mismatch: got {len(agent_ids)}, expected {self.n_players}")
        if agent_ids.count("python") == 0:
            raise ValueError("At least one seat must be 'python'.")

        self.agent_ids = list(agent_ids)

        self._env = MultiAgentPyTAG(
            self.agent_ids,
            game_id="LoveLetter",
            seed=self.seed,
            obs_type="vector",
        )

        self.one_hot_letters = [0] * len(self.letters_init)
        self.one_hot_letters_with_no = [0] * (len(self.letters_init) + 1)

        self.observation_space = 27 + 21 * self.n_players
        self.action_space = int(self._env.action_space)

        self.done: bool = False
        self.game_winner: Optional[int] = None
        self.current_player: int = 0

        self._current_raw_mask: Optional[np.ndarray] = None

        self.Round = 0

        self.Player_tokens: List[int] = [0 for _ in range(self.n_players)]
        self.Player_hands: List[List[str]] = [["No", "No"] for _ in range(self.n_players)]
        self.Player_discards: Dict[int, List[str]] = {pid: [] for pid in range(self.n_players)}
        self.Player_lives: List[bool] = [True for _ in range(self.n_players)]
        self.Player_sure_known: List[List[Optional[str]]] = [[None] * self.n_players for _ in range(self.n_players)]
        self.Player_played: List[str] = ["No" for _ in range(self.n_players)]
        self.Player_protected: List[bool] = [False for _ in range(self.n_players)]
        self.Public_memory: Dict[str, int] = self.letters_init.copy()
        self.the_remove_card: Optional[str] = None
        self.the_reserve_cards: List[str] = []
        self.left_letters_count: int = 0

        self.raw_legal_actions: List[int] = []
        self.raw_action_names: List[str] = []

        # for Java-Python
        self._history_cursor: int = 0
        self._current_round_events: List[Dict[str, Any]] = []

        self.reset()

    def reset(self) -> Optional[np.ndarray]:
        obs_dict, info_dict = self._env.reset()
        gs = self._get_java_game_state()
        self.done = False
        self.game_winner = None
        self.current_player = int(next(iter(obs_dict.keys())))
        self._current_raw_mask = np.asarray(info_dict[self.current_player]["action_mask"], dtype=bool)
        self._sync_from_tag()
        self.Round = gs.getRoundCounter()
        self.original_letters_count = int(gs.getDrawPile().getSize())
        self.Player_sure_known = [[None] * self.n_players for _ in range(self.n_players)]
        self.Player_played = ["No" for _ in range(self.n_players)]
    
    def get_player_memory_pool(self, player_id: int) -> Dict[str, int]:
        pool = self.Public_memory.copy()

        for card in self.Player_hands[player_id]:
            if card != "No":
                pool[card] -= 1

        for tid in range(self.n_players):
            if tid == player_id or not self.Player_lives[tid]:
                continue
            known = self.Player_sure_known[player_id][tid]
            if known is not None:
                pool[known] -= 1

        for k, v in pool.items():
            if v < 0:
                raise ValueError(
                    f"memory_pool negative for player {player_id}: {k}={v}. "
                    f"Public_memory={self.Public_memory}, hand={self.Player_hands[player_id]}"
                )
        return pool

    # -------------- Myself Rule ------------
    def _eliminate(self, player_id: int) -> None:
        '''Deal with the eliminated player, clear all known information about them.'''
        self.Player_sure_known[player_id] = [None] * self.n_players
        for obs in range(self.n_players):
            self.Player_sure_known[obs][player_id] = None

    def _update_known_after_play(self, player_id: int, played_card: str, prev_hands: List[List[str]]) -> None:
        '''
        Deal with the information exposure when a player plays a card. 
        If the player has two identical cards, no information is exposed. This is based on the game rules in PyTAG logic error, we designed. (It's still could be removed, we havn't tried to remove it yet.)
        '''
        target_hand = [c for c in prev_hands[player_id] if c != "No"]
        if len(target_hand) != 2:
            raise ValueError(f"Player {player_id} should have exactly two cards before play, got {prev_hands[player_id]}")
        if target_hand.count(played_card) == 1:
            for obs in range(self.n_players):
                if self.Player_sure_known[obs][player_id] == played_card:
                    self.Player_sure_known[obs][player_id] = None

    def _effect_priest(self, player_id: int, target_id: int, prev_hands: List[List[str]]) -> None:
        '''deal with the Priest effect, the player can see the target player's hand.'''
        target_hand = prev_hands[target_id]
        visible_cards = [c for c in target_hand if c != "No"]
        if len(visible_cards) != 1:
            raise ValueError(f"Target player {target_id} should have exactly one card before Priest effect, got {target_hand}")
        self.Player_sure_known[player_id][target_id] = visible_cards[0]

    def _effect_baron(self, player_id: int, target_id: int, same_card: str) -> None:
        '''deal with the Baron effect, if both players have the same card, nobody would quit, and both players would know each other's card.'''
        self.Player_sure_known[player_id][target_id] = self.Player_sure_known[target_id][player_id] = same_card

    def _effect_prince(self, target_id: int) -> None:
        '''deal with the Prince effect, the target player would discard their hand and draw a new card, and everyone would not know the target player's new hand.'''
        for obs in range(self.n_players):
            self.Player_sure_known[obs][target_id] = None

    def _effect_king(self, player_id: int, target_id: int, my_card: str, his_card: str) -> None:
        '''deal with the King effect, the two players would exchange their hands, and both players would know each other's card.(You can think this logic yourself)'''
        # Exchange the private information of both players
        for obs in range(self.n_players):
            self.Player_sure_known[obs][player_id], self.Player_sure_known[obs][target_id] = self.Player_sure_known[obs][target_id], self.Player_sure_known[obs][player_id]
        self.Player_sure_known[player_id][player_id] = self.Player_sure_known[target_id][target_id] = None

        # Both players know each other's cards
        self.Player_sure_known[player_id][target_id] = my_card
        self.Player_sure_known[target_id][player_id] = his_card

    def step(self, action_idx: int) -> Tuple[bool, Dict[str, Any]]:
        '''info: round winners, current player, player's action, all card drawn'''
        if self.done:
            raise RuntimeError("Need to reset the environment after each finished episode.")
        
        # Current acting player
        acting_pid = self.current_player
        
        info = {"round winners": None, "current player": acting_pid, "player's action": None, "all card drawn": None}

        # action_index -> decoded action (played_card, target_pid, announce_card)
        played_card, target_pid, announce_card = self._decode_action_index_from_java(action_idx=action_idx)

        # record the previous state before executing the action
        prev_round = self.Round
        prev_tokens = self.Player_tokens.copy()
        prev_left_letters_count = self.left_letters_count
        prev_hands = [hand.copy() for hand in self.Player_hands]
        prev_lives = self.Player_lives.copy()

        info["player's action"] = {
            "played_card": played_card,
            "target_player": target_pid,
            "announce_card": announce_card,
        }

        # doing action
        obs_dict, reward_dict, done, info_dict = self._env.step(int(action_idx))

        # record the card played by the acting player in this step
        self.Player_played[acting_pid] = played_card

        # done
        self.done = bool(done)

        # if done, output the gamewinner.
        if self.done:
            self.game_winner = next((int(pid) for pid, r in reward_dict.items() if float(r) > 0.0), None)
            self._current_raw_mask = None
            info["round winners"] = [self.game_winner]
            info["all card drawn"] = (prev_left_letters_count == 0)
        else:
            # next player
            self.current_player = int(next(iter(obs_dict.keys())))
            self._current_raw_mask = np.asarray(info_dict[self.current_player]["action_mask"], dtype=bool)

            # Update the game state (Player_played)
            pid = (acting_pid + 1) % self.n_players
            while pid != self.current_player:
                if not self.Player_lives[pid]:
                    self.Player_played[pid] = "No"
                pid = (pid + 1) % self.n_players

        # Update the game state (tokens, opening burn, remaining cards, player hands, protection status, survival status, discard pile, public memory pool)
        self._sync_from_tag()

        # First, determine if the round has switched
        new_round = self._get_java_game_state().getRoundCounter()

        # If the round has switched and the match is not over, we need to update the game state (Round, Player_played, Player_sure_known) and return the round winners.
        if new_round != prev_round and not self.done:

            # Game state update or clear (Round, Player_played, Player_sure_known)
            self.Round = new_round
            self.Player_played = ["No" for _ in range(self.n_players)]
            self.Player_sure_known = [[None] * self.n_players for _ in range(self.n_players)]

            winners = [pid for pid in range(self.n_players) if self.Player_tokens[pid] > prev_tokens[pid]]
            info["round winners"] = winners
            info["all card drawn"] = (prev_left_letters_count == 0)
            return self.done, info

        # If the round has not switched, we need to update the game state (Player_sure_known) based on the action taken by the acting player.
        new_lives = self.Player_lives.copy()

        # Because the TAG rule causes information exposure when a player has two identical cards, we only clear known information when the player has only one of that card.
        self._update_known_after_play(player_id=acting_pid, played_card=played_card, prev_hands=prev_hands)

        # If the round has not ended, we need to update the game state (Player_sure_known) based on the action taken by the acting player.

        # Priest's effect
        if played_card == "Priest" and target_pid != -1 and target_pid != acting_pid:
            self._effect_priest(player_id=acting_pid, target_id=target_pid, prev_hands=prev_hands)

        # If Baron's effect hasn't let anyone quit, we need to update the game state (Player_sure_known) (They have the same card)
        if played_card == "Baron" and prev_lives[acting_pid] == new_lives[acting_pid] and target_pid != -1 and target_pid != acting_pid and prev_lives[target_pid] == new_lives[target_pid]:
            same_card = prev_hands[target_pid][0]
            if same_card == "No":
                raise ValueError(f"Target player {target_pid} should have exactly one card before Baron effect, got {prev_hands[target_pid]}")
            self._effect_baron(player_id=acting_pid, target_id=target_pid, same_card=same_card)

        # Prince's effect will cause a player to discard their hand and draw a new card, and no one knows the target player's information regardless
        if played_card == "Prince" and target_pid != -1:
            self._effect_prince(target_id=target_pid)

        # King's effect
        if played_card == "King" and target_pid != -1 and target_pid != acting_pid:
            my_card = prev_hands[acting_pid][0] if prev_hands[acting_pid][0] != played_card else prev_hands[acting_pid][1]
            his_card = prev_hands[target_pid][0]
            self._effect_king(player_id=acting_pid, target_id=target_pid, my_card=my_card, his_card=his_card)

        # If the round has not ended, we need to update the game state (Player_sure_known) based on the action taken by the acting player.
        if prev_lives != new_lives:
            for pid in range(self.n_players):
                if prev_lives[pid] and not new_lives[pid]:
                    self._eliminate(player_id=pid)
        return self.done, info

    def close(self) -> None:
        pass
        #self._env.close()
    
    def get_observation(self, player_id: int) -> np.ndarray:
        if not self.Player_lives[player_id]:
            raise ValueError("We should not get loss player's observation")

        obs = np.zeros(self.observation_space, dtype=np.float32)
        p = 0

        obs[p] = self.left_letters_count / self.original_letters_count
        p += 1

        hand_cards = [c for c in self.Player_hands[player_id] if c != "No"]
        if len(hand_cards) != 2:
            raise RuntimeError(f"Player hands should have two cards, got: {self.Player_hands[player_id]}")

        for card in hand_cards:
            obs[p + self.letters_score[card] - 1] += 1.0
        p += 8

        pool = self.get_player_memory_pool(player_id)
        for i, letter_name in enumerate(self.letters_name_order):
            obs[p + i] = pool[letter_name] / 5.0
        p += 8

        max_other = max(self.Player_tokens[j] for j in range(self.n_players) if j != player_id)
        my_tokens = self.Player_tokens[player_id]

        obs[p] = max(0, my_tokens) / self.tokens_to_win
        p += 1

        obs[p] = 1.0 if my_tokens >= (self.tokens_to_win - 1) else 0.0
        p += 1

        obs[p] = 0.5 + 0.5 * ((my_tokens - max_other) / self.tokens_to_win)
        p += 1

        block = len(self.one_hot_letters_with_no)

        for i in range(self.n_players):
            target = (player_id + i) % self.n_players
            card = self.Player_sure_known[player_id][target]
            base = p + i * block
            if card is None:
                obs[base + 0] = 1.0
            else:
                obs[base + self.letters_score[card]] = 1.0
        p += block * self.n_players

        k = 0
        for i in range(1, self.n_players):
            other = (player_id + i) % self.n_players
            obs[p + k] = 1.0 if self.Player_sure_known[other][player_id] is not None else 0.0
            k += 1
        p += (self.n_players - 1)

        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            obs[p + i] = 1.0 if self.Player_lives[pid] else 0.0
        p += self.n_players

        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            obs[p + i] = 1.0 if self.Player_protected[pid] else 0.0
        p += self.n_players

        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            card = self.Player_played[pid]
            base = p + i * block
            if card == "No":
                obs[base + 0] = 1.0
            else:
                obs[base + self.letters_score[card]] = 1.0
        p += block * self.n_players

        has_visible_reserve = len(self.the_reserve_cards) > 0
        if has_visible_reserve:
            for card in self.the_reserve_cards:
                obs[p + self.letters_score[card] - 1] += 1.0
        p += 8

        if p != self.observation_space:
            raise RuntimeError(f"observation_space mismatch: filled={p} expected={self.observation_space}")

        return obs

    # Java helpers
    def get_raw_legal_actions(self) -> List[int]:
        if self.done or self._current_raw_mask is None:
            return []
        return np.where(self._current_raw_mask)[0].tolist()

    def _get_java_game_state(self):
        jenv = self._env._java_env
        cls = jenv.getClass()
        field = cls.getDeclaredField("gameState")
        field.setAccessible(True)
        return field.get(jenv)
    
    def _get_java_field(self, obj, field_name: str):
        cls = obj.getClass()
        field = cls.getDeclaredField(field_name)
        field.setAccessible(True)
        return field.get(obj)

    def _normalize_java_card_name(self, x) -> Optional[str]:
        if x is None:
            return None
        try:
            s = str(x.name())
        except Exception:
            s = str(x)

        if "." in s:
            s = s.split(".")[-1]

        mapping = {
            "GUARD": "Guard",
            "PRIEST": "Priest",
            "BARON": "Baron",
            "HANDMAID": "Handmaid",
            "PRINCE": "Prince",
            "KING": "King",
            "COUNTESS": "Countess",
            "PRINCESS": "Princess",
            "NO": "No",
        }
        return mapping.get(s.strip().upper(), s)

    def _decode_action_index_from_java(self, action_idx: int) -> Tuple[str, Optional[int], Optional[str]]:
        """
        Decode the action index from the Java environment.
        Directly use the leaves[action_idx].getAction() from the Java side as the source of truth,
        without relying on the static action table in the Python side.
        """
        jenv = self._env._java_env

        # PyTAG.java 的 source of truth: private List<ActionTreeNode> leaves
        leaves = self._get_java_field(jenv, "leaves")
        node = leaves.get(int(action_idx))
        action = node.getAction()
        if action is None:
            raise ValueError(f"Java action is None for action_idx={action_idx}")

        card_raw = self._call_method(action, "getCardType")
        target_raw = self._call_method(action, "getTargetPlayer")
        announce_raw = self._call_method(action, "getTargetCardType")

        card = self._normalize_java_card_name(card_raw)
        target = int(target_raw) if target_raw is not None else -1
        announce = self._normalize_java_card_name(announce_raw)

        return card, target, announce

    @staticmethod
    def _call_method(obj, name: str, *args):
        try:
            return getattr(obj, name)(*args)
        except Exception:
            return None

    @staticmethod
    def _card_name(card_obj) -> Optional[str]:
        if card_obj is None:
            return None
        try:
            ct = card_obj.cardType
            try:
                return str(ct.name())
            except Exception:
                return str(ct)
        except Exception:
            pass
        s = str(card_obj)
        if "(" in s:
            s = s.split("(")[0].strip()
        return s

    def _deck_to_card_names(self, deck_obj) -> List[str]:
        if deck_obj is None:
            return []
        comps = deck_obj.getComponents()
        return [self._card_name(card_obj=c) or str(c) for c in comps]
    
    def _normalize_trace_card_name(self, x: Optional[str]) -> Optional[str]:
        if x is None:
            return None

        s = str(x)
        if "." in s:
            s = s.split(".")[-1]

        mapping = {
            "GUARD": "Guard",
            "PRIEST": "Priest",
            "BARON": "Baron",
            "HANDMAID": "Handmaid",
            "PRINCE": "Prince",
            "KING": "King",
            "COUNTESS": "Countess",
            "PRINCESS": "Princess",
            "NO": "No",
        }
        return mapping.get(s.strip().upper(), s)

    def _normalize_trace_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(event)

        for key in ("actor", "target", "round_before", "round_after", "next_actor_after", "trace_index"):
            if key in out and out[key] is not None:
                try:
                    out[key] = int(out[key])
                except Exception:
                    pass

        if "card" in out:
            out["card"] = self._normalize_trace_card_name(out["card"])
        if "announce" in out:
            out["announce"] = self._normalize_trace_card_name(out["announce"])

        for state_key in ("state_before", "state_after"):
            state = out.get(state_key)
            if not isinstance(state, dict):
                continue

            if "removed_card" in state:
                state["removed_card"] = self._normalize_trace_card_name(state["removed_card"])

            if "reserve_cards" in state and isinstance(state["reserve_cards"], list):
                state["reserve_cards"] = [self._normalize_trace_card_name(x) for x in state["reserve_cards"]]

            if "player_hands" in state and isinstance(state["player_hands"], list):
                state["player_hands"] = [
                    [self._normalize_trace_card_name(x) for x in hand]
                    for hand in state["player_hands"]
                ]

            if "player_discards" in state and isinstance(state["player_discards"], list):
                state["player_discards"] = [
                    [self._normalize_trace_card_name(x) for x in disc]
                    for disc in state["player_discards"]
                ]

        return out

    def _clear_java_action_trace(self) -> None:
        jenv = self._env._java_env
        try:
            jenv.clearActionTrace()
        except Exception as e:
            raise RuntimeError(
                "Java trace API not found: clearActionTrace(). "
                "Please confirm the rebuilt ModernBoardGame.jar is the one currently loaded."
            ) from e

    def _get_java_action_trace(self) -> List[Dict[str, Any]]:
        jenv = self._env._java_env
        try:
            raw = jenv.getAndClearActionTraceJSON()
        except Exception as e:
            raise RuntimeError("Java trace API not found: getAndClearActionTraceJSON(). "
                "Please confirm the rebuilt ModernBoardGame.jar is the one currently loaded.") from e

        if raw is None:
            return []

        raw = str(raw).strip()
        if raw == "":
            return []

        try:
            data = json.loads(raw)
        except Exception as e:
            raise ValueError(f"Invalid JSON returned from Java trace API: {raw[:300]}") from e

        if not isinstance(data, list):
            raise ValueError(f"Java trace API should return a JSON list, got: {type(data)}")

        normalized: List[Dict[str, Any]] = []
        for item in data:
            if isinstance(item, dict):
                normalized.append(self._normalize_trace_event(item))
        return normalized

    def step_java(self, action_idx: int) -> Tuple[bool, Dict[str, Any]]:
        """
        mixed python + java opponents
        """
        if self.done:
            raise RuntimeError("Need to reset the environment after each finished episode.")

        acting_pid = self.current_player
        played_card, target_pid, announce_card = self._decode_action_index_from_java(action_idx=action_idx)

        info = {
            "round winners": None,
            "current player": acting_pid,
            "player's action": {
                "played_card": played_card,
                "target_player": target_pid,
                "announce_card": announce_card,
            },
            "all card drawn": None,
            "event_trace": None,
            "final score": None,
        }

        # Before this Python callback starts, clear the Java trace buffer first
        self._clear_java_action_trace()

        obs_dict, reward_dict, done, info_dict = self._env.step(int(action_idx))

        trace = self._get_java_action_trace()

        all_information = []

        for event in trace:
            state_before = event.get("state_before", {})
            state_after = event.get("state_after", {})

            all_information.append({
                "acting_pid": event.get("actor"),
                "played_card": event.get("card"),
                "target_pid": event.get("target"),
                "announce_card": event.get("announce"),

                "prev_hands": state_before.get("player_hands"),
                "prev_lives": state_before.get("player_lives"),
                "prev_round": event.get("round_before"),
                "prev_scores": state_before.get("game_scores"),
                "prev_protected": state_before.get("player_protected"),
                "prev_left_letters_count": state_before.get("draw_pile_size"),

                "new_hands": state_after.get("player_hands"),
                "new_lives": state_after.get("player_lives"),
                "new_round": event.get("round_after"),
                "new_scores": state_after.get("game_scores"),
                "new_protected": state_after.get("player_protected"),
                "new_left_letters_count": state_after.get("draw_pile_size"),
                "next_actor_after": event.get("next_actor_after"),
            })

        for info_item in all_information:

            # Update or clear the game state (Round, Player_played, Player_sure_known)
            if info_item["new_round"] != info_item["prev_round"]:
                self.Round = info_item["new_round"]
                self.Player_tokens = info_item["new_scores"]
                self.Player_hands = info_item["new_hands"]
                self.Player_lives = info_item["new_lives"]
                self.Player_protected = info_item["new_protected"]
                self.left_letters_count = info_item["new_left_letters_count"]
                self.Player_played = ["No" for _ in range(self.n_players)]
                self.Player_sure_known = [[None] * self.n_players for _ in range(self.n_players)]
            else:

                # Record the card played by the acting player in this step
                self.Player_played[info_item["acting_pid"]] = info_item["played_card"]
                self.Player_lives = info_item["new_lives"]
                self.Player_tokens = info_item["new_scores"]
                self.Player_protected = info_item["new_protected"]
                self.left_letters_count = info_item["new_left_letters_count"]

                # Because the TAG rule causes information exposure when a player has two cards of the same name, we only clear known information when the player has only one of that card
                self._update_known_after_play(player_id=info_item["acting_pid"], played_card=info_item["played_card"], prev_hands=info_item["prev_hands"])

                # Update the game state (Player_played)
                pid = (info_item["acting_pid"] + 1) % self.n_players
                while pid != info_item["next_actor_after"]:
                    if not info_item["new_lives"][pid]:
                        self.Player_played[pid] = "No"
                    pid = (pid + 1) % self.n_players

                # If the round has not switched, we need to update the game state (Player_sure_known) based on the action taken by the acting player.

                # Priest's effect
                if info_item["played_card"] == "Priest" and info_item["target_pid"] != -1 and info_item["target_pid"] != info_item["acting_pid"]:
                    self._effect_priest(player_id=info_item["acting_pid"], target_id=info_item["target_pid"], prev_hands=info_item["prev_hands"])

                # Baron's effect will not cause the acting player or the target player to be eliminated, so only known information will be updated
                if info_item["played_card"] == "Baron" and info_item["prev_lives"][info_item["acting_pid"]] == info_item["new_lives"][info_item["acting_pid"]] and info_item["target_pid"] != -1 and info_item["target_pid"] != info_item["acting_pid"] and info_item["prev_lives"][info_item["target_pid"]] == info_item["new_lives"][info_item["target_pid"]]:
                    same_card = info_item["prev_hands"][info_item["target_pid"]][0]
                    if same_card == "No":
                        raise ValueError(f"Target player {info_item['target_pid']} should have exactly one card before Baron effect, got {info_item['prev_hands'][info_item['target_pid']]}")
                    self._effect_baron(player_id=info_item["acting_pid"], target_id=info_item["target_pid"], same_card=same_card)

                # Prince's effect will cause the player to discard their hand and draw a new card, so no one knows the target_pid's information
                if info_item["played_card"] == "Prince" and info_item["target_pid"] != -1:
                    self._effect_prince(target_id=info_item["target_pid"])

                # King's effect
                if info_item["played_card"] == "King" and info_item["target_pid"] != -1 and info_item["target_pid"] != info_item["acting_pid"]:
                    my_card = info_item["prev_hands"][info_item["acting_pid"]][0] if info_item["prev_hands"][info_item["acting_pid"]][0] != info_item["played_card"] else info_item["prev_hands"][info_item["acting_pid"]][1]
                    his_card = info_item["prev_hands"][info_item["target_pid"]][0]
                    self._effect_king(player_id=info_item["acting_pid"], target_id=info_item["target_pid"], my_card=my_card, his_card=his_card)

                # If the round has not switched, update (Player_sure_known), clear the known information for eliminated players
                if info_item["prev_lives"] != info_item["new_lives"]:
                    for pid in range(self.n_players):
                        if info_item["prev_lives"][pid] and not info_item["new_lives"][pid]:
                            self._eliminate(player_id=pid)

        self.done = bool(done)

        if self.done:
            self.game_winner = next((int(pid) for pid, r in reward_dict.items() if float(r) > 0.0), None)
            self._current_raw_mask = None
        else:
            self.current_player = int(next(iter(obs_dict.keys())))
            self._current_raw_mask = np.asarray(info_dict[self.current_player]["action_mask"], dtype=bool)

        # Sync the final state from Java to the wrapper
        self._sync_from_tag()
        new_round = self._get_java_game_state().getRoundCounter()
        self.Round = new_round

        info["event_trace"] = trace

        if self.done:
            info["round winners"] = [self.game_winner]
            info["final score"] = self.Player_tokens.copy()
            return self.done, info

        return self.done, info

    def _sync_from_tag(self) -> None:
        """
        Update tokens, burned cards at the start of the round, remaining card count, player hands, protection status, survival status, discard pile, public memory pool
        """
        gs = self._get_java_game_state()

        self.Player_tokens = [int(gs.getGameScore(pid)) for pid in range(self.n_players)]
        self.the_remove_card = self._card_name(card_obj=gs.getRemovedCard())
        self.the_reserve_cards = self._deck_to_card_names(deck_obj=gs.getReserveCards())
        self.left_letters_count = int(gs.getDrawPile().getSize())

        hand_decks = gs.getPlayerHandCards()
        self.Player_hands = []
        for pid in range(self.n_players):
            cards = self._deck_to_card_names(deck_obj=hand_decks.get(pid))
            while len(cards) < 2:
                cards.append("No")
            self.Player_hands.append(cards[:2])

        self.Player_protected = [bool(gs.isProtected(pid)) for pid in range(self.n_players)]
        self.Player_lives = [int(hand_decks.get(pid).getSize()) > 0 for pid in range(self.n_players)]

        discard_decks = gs.getPlayerDiscardCards()

        for pid in range(self.n_players):
            disc = self._deck_to_card_names(deck_obj=discard_decks.get(pid))
            self.Player_discards[pid] = disc

        public_memory = self.letters_init.copy()
        for card in self.the_reserve_cards:
            if card in public_memory:
                public_memory[card] -= 1
        for pid in range(self.n_players):
            for card in self.Player_discards[pid]:
                if card in public_memory:
                    public_memory[card] -= 1
        for k in public_memory:
            public_memory[k] = max(0, public_memory[k])
        self.Public_memory = public_memory
        self.raw_legal_actions = self.get_raw_legal_actions()
        self.raw_action_names = [PYTAG_LOVELETTER_ACTIONS.get(a, f"unknown:{a}") for a in self.raw_legal_actions]
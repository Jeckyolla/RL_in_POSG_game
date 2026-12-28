import random
import torch
from typing import Dict, List, Optional, Tuple

class LetterEnv:
    """My version of Love Letter game environment (All Python code, no Java)"""

    def __init__(self, n_players: int = 3, seed: Optional[int] = None, verbose: bool = True):
        self.n_players = int(n_players)
        self.verbose = bool(verbose)
        self.seed = random.randint(0, 114514) if seed is None else seed
        self._rng = random.Random(self.seed)

        # Define the number of tokens needed to win based on the number of players
        if self.n_players == 2:
            self.tokens_to_win = 7
        elif self.n_players == 3:
            self.tokens_to_win = 5
        elif self.n_players == 4:
            self.tokens_to_win = 4
        else:
            raise ValueError(f"n_players must be 2, 3 or 4, got {self.n_players}.")

        # 2-player rule: 3 more cards are removed face-up.
        self.n_face_up_removed = 3 if self.n_players == 2 else 0

        # Define the initial deck composition: name -> amount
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

        # Define the card scores: name -> score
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
        # Define the card names by score: score -> name
        self.letters_name: Dict[int, str] = {v: k for k, v in self.letters_score.items()}

        # Prepare for Observation
        self.one_hot_letters = [0] * len(self.letters_init)
        self.one_hot_letters_with_no = [0] * (len(self.letters_init) + 1)
        # Players' observation (22 * n + 28), with 3-4 players also the ruled-out cards (8 * n).
        # With 2 players they are left out, so that the existing 2-player models still fit.
        self.observe_ruled_out = self.n_players > 2
        self.observation_space = 22 * self.n_players + 28 + (8 * self.n_players if self.observe_ruled_out else 0)
        # Deck size after setup = total - burn card - face-up removed cards - initial hands
        self.original_letters_count = (sum(self.letters_init.values()) - 1 - self.n_face_up_removed - self.n_players)
        # letters' name order
        self.letters_name_order = ["Guard","Priest","Baron","Handmaid","Prince","King","Countess","Princess"]

        # Define the action space
        # - Base actions = Guard (n_opp * 7) + Priest (n_opp) + Baron (n_opp) + Maid (1) + Prince (n_players) + King (n_opp) + Countess (1) + Princess (1)
        # - Plus no-effect actions for each card type (8)
        self.action_space = self._compute_action_space()

        # Total value of all cards in the deck (= 54), used to normalize discard-pile sums
        self.total_card_value = sum(self.letters_score[c] * n for c, n in self.letters_init.items())

        # Initialize the game state
        self.reset()

    # -------------------------- Reset / State --------------------------
    def reset(self) ->None:
        """Start a new match"""
        self.Player_tokens: List[int] = [0 for _ in range(self.n_players)]
        # True after two or more players reached tokens_to_win with the same (highest) token count
        self.overtime = False
        self.done = False
        self.game_winner: int = None

        self.reset_round(start_player=0)

    def reset_round(self, start_player: int) -> None:
        """Start a new round."""
        self.current_player = int(start_player) % self.n_players

        # Real deck state (drawing cards will change the real deck)
        self.letters: Dict[str, int] = self.letters_init.copy()
        self.left_letters_count = sum(self.letters.values())

        # Public_memory: Only remove cards that have been publicly revealed (played/discarded/revealed on elimination, etc.).
        # At the start of the game, no cards have been publicly revealed.
        self.Public_memory: Dict[str, int] = self.letters_init.copy()

        # Player states
        self.Player_hands: List[List[str]] = [["No", "No"] for _ in range(self.n_players)]
        self.Player_lives: List[bool] = [True for _ in range(self.n_players)]
        self.Player_played: List[str] = ["No" for _ in range(self.n_players)]
        self.Player_protected: List[bool] = [False for _ in range(self.n_players)]

        # Sum of the values of the cards in each player's discard pile (used for tie-breaks)
        self.Player_discard_sum: List[int] = [0 for _ in range(self.n_players)]

        # Player known information (private information obtained through Priest/Baron/King, etc.)
        # Player_sure_known[observer][target] = card_name (None if unknown)
        self.Player_sure_known: List[List[Optional[str]]] = [[None] * self.n_players for _ in range(self.n_players)]

        # Cards that a player's hand cannot be, public information from Baron results, wrong Guard guesses
        # and playing the Prince or the King (then the other card is not the Countess)
        # Player_ruled_out[target][card score - 1] = True if everybody can tell that target does not hold the card
        self.Player_ruled_out: List[List[bool]] = [[False] * len(self.letters_init) for _ in range(self.n_players)]

        # Burn card (this card will be hidden, unless a player discards and the deck is empty)
        self.the_remove_card = self.random_remove_letter()

        # 2-player only: remove 3 more cards face-up (public information)
        self.face_up_removed: List[str] = []
        for _ in range(self.n_face_up_removed):
            card = self.random_remove_letter()
            self.face_up_removed.append(card)
            self._reveal_public_card(card)

        # Initial stage: Each player draws 1 card (hidden)
        for pid in range(self.n_players):
            self.draw_letter(pid)

        # Let the first acting player enter the "after drawing, can act" state
        self.start_turn(self.current_player)

        # Verbose output for debugging
        if self.verbose:
            print(f"Started hand: {self.Player_hands}")
            if self.face_up_removed:
                print(f"Face-up removed cards: {self.face_up_removed}")
            for i in range(self.n_players):
                print(f"Player {i} memory_pool: {self.get_player_memory_pool(i)}")
                print(f"Player {i} played card: {self.Player_played[i]}")

    # -------------------------- Round / Match --------------------------

    def end_round(self, winners: List[int]) -> None:
        """
        When the round ends, every round winner gets a token, then start the next round or end the game.
        A round can have several winners (full tie in check_no_card), so several players can reach
        tokens_to_win at the same time. The match ends only when exactly one player has the highest
        token count and that count is >= tokens_to_win. If the highest count is shared, the match goes
        into overtime and continues until one player leads alone.
        """
        if len(winners) == 0:
            raise RuntimeError("A round should have at least one winner.")

        for w in winners:
            self.Player_tokens[w] += 1

        if self.verbose:
            print(f"[ROUND END] winners={winners} tokens={self.Player_tokens} target={self.tokens_to_win}")

        top = max(self.Player_tokens)
        leaders = [pid for pid, t in enumerate(self.Player_tokens) if t == top]
        if top >= self.tokens_to_win:
            if len(leaders) == 1:
                self.done = True
                self.game_winner = leaders[0]
                if self.verbose:
                    print(f"[MATCH END] winner is Player {leaders[0]}. tokens={self.Player_tokens}")
                return
            # Two or more players share the highest count at/above the target: keep playing
            self.overtime = True
            if self.verbose:
                print(f"[OVERTIME] players {leaders} are tied at {top} tokens.")

        # A round winner starts the next round (current_player was set in step())
        self.reset_round(start_player=self.current_player)

    def _choose_next_starter(self, winners: List[int]) -> int:
        """The round winner starts the next round; with several winners, pick one at random (seeded)."""
        if len(winners) == 1:
            return winners[0]
        return self._rng.choice(winners)

    # -------------------------- Memory Model --------------------------

    def get_player_memory_pool(self, player_id: int) -> Dict[str, int]:
        """
        The player's "memory pool" (from the player's perspective, which cards might still be unknown).
        Calculation as follows:
        The player's "memory pool" = (public card pool) - (the player's current hand) - (the player's known information, e.g., through Priest/King, etc.)

        Public card pool only removes *publicly revealed* cards (cards that have been played/disclosed/revealed during elimination, etc.)
        Player known information and current hand are private information, so they do not affect the public card pool
        """
        pool = self.Public_memory.copy()

        # remove the player's own hand cards from the public memory pool
        for card in self.Player_hands[player_id]:
            if card != "No":
                pool[card] -= 1

        # remove the cards that the player knows for sure about other players from the public memory pool
        for tid in range(self.n_players):
            if tid == player_id or not self.Player_lives[tid]:
                continue
            known = self.Player_sure_known[player_id][tid]
            if known is not None:
                pool[known] -= 1

        # Debugging: If the memory pool has negative values, it indicates a bug in the game logic
        for k, v in pool.items():
            if v < 0:
                raise ValueError(
                    f"memory_pool negative for player {player_id}: {k}={v}. "
                    f"Public_memory={self.Public_memory}, hand={self.Player_hands[player_id]}"
                )
        return pool
    
    def _update_known_after_discard_loss(self, target_id: int) -> None:
        """
        Let all players' known information about the target player become invalid.
        When the target player's hand changes, causing previously known information to become invalid, call this method.
        (For example, Prince discards + draws, elimination, etc.)
        """
        for obs in range(self.n_players):
            self.Player_sure_known[obs][target_id] = None
        self.Player_ruled_out[target_id] = [False] * len(self.letters_init)

    def _rule_out(self, target_id: int, scores: List[int]) -> None:
        """Everybody can tell that the target player's hand is none of the cards with these scores."""
        for score in scores:
            self.Player_ruled_out[target_id][score - 1] = True

    def _update_known_after_play(self, target_id: int, played_card: str) -> None:
        """
        While the target player plays a card, update the known information about the target player.
        If the observer previously knew that the target player had the played card, that knowledge is now invalid.
        Otherwise, the observer's previously known card is still in the target player's hand, so we keep that card.
        """
        if played_card is None:
            return
        for obs in range(self.n_players):
            if self.Player_sure_known[obs][target_id] == played_card:
                self.Player_sure_known[obs][target_id] = None

        # A ruled-out card can only be played right after drawing it, so the old hand card is still there.
        # Any other card may have been the old hand card, then nothing is known about the remaining one.
        if not self.Player_ruled_out[target_id][self.letters_score[played_card] - 1]:
            self.Player_ruled_out[target_id] = [False] * len(self.letters_init)

        # With the Countess in hand, the Countess must be played instead of the Prince or the King
        if played_card in ("Prince", "King"):
            self._rule_out(target_id, [self.letters_score["Countess"]])

    def _reveal_public_card(self, card: Optional[str]) -> None:
        """The card information has become public information -> remove it from the public card pool."""
        if card is None or card == "No":
            return
        if card not in self.Public_memory:
            raise ValueError(f"Unknown card in public reveal: {card}")
        self.Public_memory[card] -= 1
        if self.Public_memory[card] < 0:
            raise ValueError(
                f"Public_memory negative for {card}. This means you revealed more {card} than exist."
            )
    # -------------------------- Additional situation --------------------------

    def _advance_to_next_actor(self) -> None:
        """If the current player has been eliminated, clear all states of that player and move to the next player."""
        while not self.Player_lives[self.current_player]:
            self.Player_played[self.current_player] = "No"
            self.Player_protected[self.current_player] = False
            self.current_player = (self.current_player + 1) % self.n_players

    # -------------------------- Action Space --------------------------

    def _compute_action_space(self) -> int:
        n_opp = self.n_players - 1
        base_total = (
            n_opp * 7
            + n_opp
            + n_opp
            + 1
            + self.n_players
            + n_opp
            + 1
            + 1
        )
        no_effect_total = len(self.letters_score)  # 8
        return base_total + no_effect_total

    def _available_letters(self) -> List[str]:
        """return a list of letters that are still available in the deck (not yet drawn)"""
        return [letter for letter, count in self.letters.items() for _ in range(count)]

    # -------------------------- Core Game Ops --------------------------

    def random_remove_letter(self) -> str:
        """Randomly remove a letter from the deck as a burn card (hidden)."""
        available_letters = self._available_letters()
        if not available_letters:
            raise RuntimeError("Deck is empty: cannot remove a letter.")
        drawn_letter = self._rng.choice(available_letters)
        self.letters[drawn_letter] -= 1
        self.left_letters_count -= 1
        return drawn_letter
    
    def start_turn(self, player_id: int) -> Optional[Tuple[List[int], int]]:
        """
        Epoch start: The player draws a card and prepares to act.
        - Clear the player's protection status (Handmaid effect lasts until the start of your next turn)
        - Check if there is only one player left -> Check terminal condition, return winner
        - Draw a card to make the player's hand two cards -> Check terminal condition, return winner
        """
        # The player should be alive when entering the start_turn() function
        if not self.Player_lives[player_id]:
            raise ValueError("Player should alive in start_turn() function")

        # Start of the turn: Clear the protection status (Handmaid effect lasts until the start of your next turn)
        if self.Player_protected[player_id]:
            self.Player_protected[player_id] = False

        # Check if there is only one player left -> Check terminal condition, return winner
        winner = self.check_only_one_player()
        if winner is not None:
            if self.verbose:
                print(f"There is only one player. The winner is Players {winner}")
            return [winner], winner
        
        # Draw phase: Only draw if there is an empty slot in the hand (normal turns should have one slot as "No")
        hand = self.Player_hands[player_id]
        if "No" in hand:
            if self.verbose:
                print(f"Player {player_id} prepare to draw a letter.")
            drawn, winners = self.draw_letter(player_id)
            if self.verbose and drawn is not None:
                print(f"Player {player_id} Hands: {self.Player_hands[player_id]}")

            # If deck is empty, return winners
            if drawn is None and winners is not None:
                if self.verbose:
                    print(f"Deck is empty. The winners are Players {winners}")
                # A round winner (not the player who was about to draw) starts the next round
                return winners, self._choose_next_starter(winners)
        else:
            raise ValueError("Player hand is full before draw. Turn-start draw should have a slot.")
        
        return None

    def draw_letter(self, player_id: int) -> Tuple[Optional[str], Optional[List[int]]]:
        """Draw a letter from the deck and add it to the player's hand (hidden)."""
        available = self._available_letters()

        # If the deck is empty, return the winners
        if not available:
            winners = self.check_no_card()
            return None, winners

        drawn_letter = self._rng.choice(available)

        hand = self.Player_hands[player_id]
        if hand[0] == "No":
            hand[0] = drawn_letter
        elif hand[1] == "No":
            hand[1] = drawn_letter
        else:
            raise RuntimeError("Player hand is full (both slots occupied).")

        self.letters[drawn_letter] -= 1
        self.left_letters_count -= 1
        return drawn_letter, None

    def get_hand_card(self, player_id: int) -> str:
        """Find the card in the player's hand."""
        left = self.Player_hands[player_id][0]
        right = self.Player_hands[player_id][1]
        if left != "No":
            return left
        if right != "No":
            return right
        raise ValueError("Player should have at least one card.")

    def play_letter(self, player_id: int, card: str) -> None:
        """
        Player plays (discards) a card -> public information.
        - Remove from player's hand
        - Update Player played table
        - Update Public_memory table (because everyone has seen this card)
        """
        hand = self.Player_hands[player_id]
        if card not in hand:
            raise ValueError("Player does not have the specified card to play.")
        idx = hand.index(card)
        hand[idx] = "No"
        self.Player_played[player_id] = card
        self.Player_discard_sum[player_id] += self.letters_score[card]
        self._reveal_public_card(card)
        self._update_known_after_play(player_id, card)

    def discard_and_draw_letter(self, player_id: int) -> None:
        """
        Prince effect: The player discards their hand (publicly), then draws a card.
        If the deck is empty, the player receives a burn card (visible only to themselves).
        """
        # Hand replaced -> Any previous sure known information about this player will become invalid.
        self._update_known_after_discard_loss(player_id)

        # Get the player's hand and discard it (publicly)
        discarded = self.get_hand_card(player_id)

        self.Player_hands[player_id][0] = "No"
        self.Player_hands[player_id][1] = "No"
        self._reveal_public_card(discarded)

        # The discarded card goes into this player's discard pile
        self.Player_discard_sum[player_id] += self.letters_score[discarded]

        # If the discarded card is the Princess, the player is eliminated (discard phase is public)
        if discarded == "Princess":
            self._eliminate(player_id, is_public=False)
            return

        # If the deck is empty, the player receives the burn card (visible only to themselves)
        if not self._available_letters():
            self.Player_hands[player_id][0] = self.the_remove_card
        else:
            self.draw_letter(player_id)

    # -------------------------- Terminal Checks --------------------------

    def check_no_card(self) -> Optional[List[int]]:
        """check the deck count, if it's 0, then calculate the scores and return the winners"""

        if self.left_letters_count != 0:
            return None

        alive_scores: List[Tuple[int, int]] = []
        for pid in range(self.n_players):

            # Only consider players who are still alive
            if not self.Player_lives[pid]:
                continue

            # Find the player's hand card and its score
            card = self.get_hand_card(pid)
            score = self.letters_score[card]
            alive_scores.append((pid, score))

        # Find the maximum score among alive players
        best = max(score for _, score in alive_scores)
        winners = [pid for pid, score in alive_scores if score == best]

        # Tie-break: among tied players, the one with the highest discard-pile sum wins.
        if len(winners) > 1:
            best_sum = max(self.Player_discard_sum[pid] for pid in winners)
            winners = [pid for pid in winners if self.Player_discard_sum[pid] == best_sum]
            if self.verbose:
                print(f"Tie on hand value, discard sums: {self.Player_discard_sum} -> winners {winners}")

        # Still tied on both hand value and discard-pile sum: all tied players win the round (original rule).
        if len(winners) > 1 and self.verbose:
            print(f"Full tie (hand value {best}, discard sum {self.Player_discard_sum[winners[0]]}) -> all of {winners} win the round")

        return winners

    def check_only_one_player(self) -> Optional[int]:
        """Check if only one player is left"""
        if sum(self.Player_lives) == 1:
            return self.Player_lives.index(True)
        return None

    # -------------------------- Actions Encoding --------------------------

    def _available_actions(self, player_id: int, card1: str, card2: str) -> List[int]:
        """Return the list of available action indices for the current player (excluding eliminated targets)"""
        n_opp = self.n_players - 1

        sizes = {
            "Guard": n_opp * 7,
            "Priest": n_opp,
            "Baron": n_opp,
            "Handmaid": 1,
            "Prince": self.n_players,
            "King": n_opp,
            "Countess": 1,
            "Princess": 1,
        }
        order = ["Guard", "Priest", "Baron", "Handmaid", "Prince", "King", "Countess", "Princess"]

        if card1 not in sizes or card2 not in sizes:
            raise ValueError(f"Unknown card: {card1} or {card2}")
        
        # When the player has Countess and either King or Prince, they must play Countess (only one action available)
        if "Countess" in (card1, card2) and ("King" in (card1, card2) or "Prince" in (card1, card2)):
            start = sum(sizes[c] for c in order[:order.index("Countess")])
            return [start]

        res: List[int] = []
        x = [card1, card2]
        if card1 == card2:
            x = [card1]  # Only one card type to consider
        for card in x:
            start = sum(sizes[c] for c in order[:order.index(card)])
            total = sizes[card]
            end = start + total

            if card in {"Guard", "Priest", "Baron", "King"}:
                # Every opponent corresponds to a segment of actions (Guard=7, others=1)
                per_target = total // n_opp
                actions: List[int] = []

                # opponent's order: after player_id, in order, skipping self
                opp_ids = [(player_id + k) % self.n_players for k in range(1, self.n_players)]

                for j, tid in enumerate(opp_ids):

                    # If the target is eliminated or protected, skip that target's action segment
                    if (not self.Player_lives[tid]) or self.Player_protected[tid]:
                        continue
                    
                    seg_start = start + j * per_target
                    seg_end = seg_start + per_target
                    actions.extend(range(seg_start, seg_end))

                res.extend(actions)

                # If all other players are protected or eliminated, the card becomes ineffective
                if all((not self.Player_lives[tid]) or self.Player_protected[tid] for tid in opp_ids):
                    res.append(self._encode_no_effect(card))
                continue

            if card == "Prince":
                actions = []

                # Target's order: player_id itself first, then the opponents (relative seats, same as the observation)
                for k in range(self.n_players):
                    tid = (player_id + k) % self.n_players

                    # If the target is eliminated or protected, skip that target's action segment
                    if not self.Player_lives[tid] or self.Player_protected[tid]:
                        continue
                    actions.append(start + k)
                res.extend(actions)
                continue

            res.extend(list(range(start, end)))

        return res

    def agent_actions(self, player_id: int) -> List[int]:
        """
        The legal actions without the Guard guesses that player_id can tell are wrong. This is a help
        for the model, not a rule of the game: people and the fixed players use _available_actions().
        Only for 3-4 players, so that the existing 2-player models and results stay the same.

        It uses only what player_id may know: the own hand, the public cards, the cards seen through
        Priest/Baron/King and the ruled-out cards. A target for whom every guess is wrong (e.g. known to
        hold a Guard) is left out as well. Only if no target has a possible guess, all guesses stay: the
        Guard can then still be played without effect, otherwise the player could be forced to play the
        Princess.
        """
        legal = self._available_actions(player_id, *self.Player_hands[player_id])
        if self.n_players == 2 or "Guard" not in self.Player_hands[player_id]:
            return legal

        n_guard = 7 * (self.n_players - 1)      # The Guard actions come first, 7 guesses per opponent
        pool = self.get_player_memory_pool(player_id)
        guesses = [a for a in legal if a < n_guard]
        possible: List[int] = []
        for a in guesses:
            target = (player_id + 1 + a // 7) % self.n_players
            card = self.letters_name_order[a % 7 + 1]       # Guess order = card order without the Guard
            known = self.Player_sure_known[player_id][target]
            if known is not None:
                ok = card == known
            else:
                ok = pool[card] > 0 and not self.Player_ruled_out[target][self.letters_score[card] - 1]
            if ok:
                possible.append(a)
        return (possible or guesses) + [a for a in legal if a >= n_guard]

    def _encode_no_effect(self, card: str) -> int:
        """Map no-effect action indices"""
        base_total = self.action_space - len(self.letters_score)
        return base_total + (self.letters_score[card] - 1)

    def _decode_action(self, player_id: int, action_idx: int) -> Dict[str, Optional[object]]:
        """Decode the action index to the corresponding card and parameters"""
        n_opp = self.n_players - 1
        order = ["Guard", "Priest", "Baron", "Handmaid", "Prince", "King", "Countess", "Princess"]
        base_total = self.action_space - len(self.letters_score)

        # No available player to target
        if action_idx >= base_total:
            card_score = (action_idx - base_total) + 1
            if card_score not in self.letters_name:
                raise ValueError("No-effect card_score out of range.")
            card = self.letters_name[card_score]
            return {"card": card, "target": None, "guess": None}

        sizes = {
            "Guard": n_opp * 7,
            "Priest": n_opp,
            "Baron": n_opp,
            "Handmaid": 1,
            "Prince": self.n_players,
            "King": n_opp,
            "Countess": 1,
            "Princess": 1,
        }

        start = 0
        card = None
        for c in order:
            end = start + sizes[c]
            if start <= action_idx < end:
                card = c
                break
            start = end
        if card is None:
            raise ValueError(f"action_idx out of range: {action_idx}")

        offset = action_idx - start

        # Creat e the opponent order (consistent with _available_actions)
        opp_ids = [(player_id + k) % self.n_players for k in range(1, self.n_players)]

        # Decode the action based on the card type
        if card == "Guard":
            target_pos = offset // 7    # The order of the opponent to target
            guess_pos = offset % 7      # The card being guessed
            target_id = opp_ids[target_pos]
            guess_table = ["Priest", "Baron", "Handmaid", "Prince", "King", "Countess", "Princess"]
            guess_card = guess_table[guess_pos]
            return {"card": "Guard", "target": target_id, "guess": guess_card}

        if card in ("Priest", "Baron", "King"):
            target_id = opp_ids[offset]
            return {"card": card, "target": target_id, "guess": None}

        if card == "Prince":
            target_id = (player_id + offset) % self.n_players    # offset 0 = self (consistent with _available_actions)
            return {"card": "Prince", "target": target_id, "guess": None}

        return {"card": card, "target": None, "guess": None}

    # -------------------------- Card Effects --------------------------

    def _eliminate(self, player_id: int, is_public: bool) -> None:
        """Handle player elimination"""
        self.Player_lives[player_id] = False
        if self.verbose:
            print(f"Player {player_id} is eliminated.")

        # Player eliminated; any information about this player should be cleared.
        self._update_known_after_discard_loss(player_id)
        self.Player_sure_known[player_id] = [None] * self.n_players

        if is_public:
            public_card = self.get_hand_card(player_id)
            self._reveal_public_card(public_card)

    def _check_target_player(self, target: Optional[int]) -> bool:
        """Check if the target is valid"""
        if target is None:
            if self.verbose:
                print("Other players are protected.")
            return False
        if not self.Player_lives[target]:
            raise ValueError("We cannot choose players who are eliminated.")
        if self.Player_protected[target]:
            raise ValueError("We cannot choose players who are protected.")
        return True

    def apply_letter_effect(self, player_id: int, act: Dict[str, object]) -> None:
        """Handle the effect of a played card"""
        card = act["card"]
        handlers = {
            "Guard": self._effect_guard,
            "Priest": self._effect_priest,
            "Baron": self._effect_baron,
            "Handmaid": self._effect_handmaid,
            "Prince": self._effect_prince,
            "King": self._effect_king,
            # "Countess": self._effect_countess,
            "Princess": self._effect_princess,
        }
        if card in handlers:
            handlers[card](player_id, act)

    def _effect_guard(self, player_id: int, act: Dict[str, object]) -> None:
        target = act.get("target")
        guess = act.get("guess")

        # Check if the target is valid
        if not self._check_target_player(target):
            return
        if target == player_id:
            raise ValueError("Guard cannot target yourself.")

        target_card = self.get_hand_card(target)
        if target_card is None:
            raise ValueError("The target player should have one card.")

        if guess == target_card:
            self._eliminate(player_id=target, is_public=True)
        else:
            self._rule_out(target, [self.letters_score[guess]])

    def _effect_priest(self, player_id: int, act: Dict[str, object]) -> None:
        target = act.get("target")

        # Check if the target is valid
        if not self._check_target_player(target=target):
            return
        if target == player_id:
            raise ValueError("Priest cannot target yourself.")
        
        self.Player_sure_known[player_id][target] = self.get_hand_card(target)

    def _effect_baron(self, player_id: int, act: Dict[str, object]) -> None:
        target = act.get("target")

        # Check if the target is valid
        if not self._check_target_player(target):
            return
        if target == player_id:
            raise ValueError("Baron cannot target yourself.")

        my_card = self.get_hand_card(player_id)
        his_card = self.get_hand_card(target)

        if my_card is None or his_card is None:
            raise ValueError("The target player and ourself should have one card.")

        # Player's hand card is larger than the opponent's, the opponent is eliminated
        if self.letters_score[my_card] > self.letters_score[his_card]:
            self._eliminate(target, is_public=True)
            self._rule_out(player_id, list(range(1, self.letters_score[his_card] + 1)))    # The winner's card is higher
        elif self.letters_score[my_card] < self.letters_score[his_card]:
            self._eliminate(player_id, is_public=True)
            self._rule_out(target, list(range(1, self.letters_score[my_card] + 1)))
        else:
            # If the cards are equal, no one is eliminated, but both players know each other's cards
            self.Player_sure_known[player_id][target], self.Player_sure_known[target][player_id] = my_card, his_card

            # Everybody else can tell that it is a pair, so at least two copies must not have been revealed yet
            no_pair = [self.letters_score[c] for c, count in self.Public_memory.items() if count < 2]
            for pid in (player_id, target):
                self._rule_out(pid, no_pair)

    def _effect_handmaid(self, player_id: int, act: Dict[str, object]) -> None:
        if self.verbose:
            print(f"Player {player_id} is protected.")
        self.Player_protected[player_id] = True

    def _effect_prince(self, player_id: int, act: Dict[str, object]) -> None:
        target = act.get("target")
        
        # Check if the target is valid
        if not self._check_target_player(target=target):
            return

        self.discard_and_draw_letter(target)

    def _effect_king(self, player_id: int, act: Dict[str, object]) -> None:
        target = act.get("target")
        if not self._check_target_player(target):
            return
        if target == player_id:
            raise ValueError("King cannot target yourself.")

        my_card = self.get_hand_card(player_id)
        his_card = self.get_hand_card(target)

        # Exchange the cards in hand between the two players
        self.Player_hands[player_id] = [his_card, "No"]
        self.Player_hands[target] = [my_card, "No"]

        # Hidden information: all observers' known information about the two players is swapped.
        for obs in range(self.n_players):
            self.Player_sure_known[obs][player_id], self.Player_sure_known[obs][target] = self.Player_sure_known[obs][target], self.Player_sure_known[obs][player_id]
        self.Player_sure_known[player_id][player_id] = self.Player_sure_known[target][target] = None

        # Public information about the two hands moves with the cards
        self.Player_ruled_out[player_id], self.Player_ruled_out[target] = self.Player_ruled_out[target], self.Player_ruled_out[player_id]

        # Hidden information: the two players now know each other's cards
        self.Player_sure_known[player_id][target] = my_card
        self.Player_sure_known[target][player_id] = his_card

    def _effect_princess(self, player_id: int, act: Dict[str, object]) -> None:
        self._eliminate(player_id=player_id, is_public=True)

    # -------------------------- step() --------------------------

    def step(self, action_idx: int) -> Tuple[float, bool, Dict[str, object]]:
        """
        Step:
        - Current player plays a card and its effect is applied
        - The turn moves to the next player (skipping eliminated players and clearing their state when it's their turn)
        - The next surviving player enters the turn start state (clearing protection, drawing a card; if the deck is empty, return winners)
        """

        pid = self.current_player
        hand = self.Player_hands[pid]

        info = {"round winners": None, "current player": pid, "player's action": None, "next player": None, "all card drawn": None}

        # Print the remaining deck count for debugging
        if self.verbose:
            print(f"Deck left: {self.left_letters_count}")
        if "No" in hand:
            raise ValueError("Step called before draw. Call start_turn() so player has 2 cards before action.")
        
        # decode the action index to get the card and its parameters
        act = self._decode_action(player_id=pid, action_idx=action_idx)
        if self.verbose:
            print(f"Player {pid} plays action idx {action_idx}, decoded as {act}")
        
        self.play_letter(pid, act["card"])       # Remove the played card and update Player_played
        self.apply_letter_effect(pid, act)       # Apply the card's effect (possibly eliminating a player)

        # Check the player's memory pool for debugging
        if self.verbose:
            print(f"Turn played card: {self.Player_played}")
            for i in range(self.n_players):
                if self.Player_lives[i]:
                    print(f"Player {i} memory_pool: {self.get_player_memory_pool(i)}")
                    print(f"Player {i} Player_sure_known: {self.Player_sure_known[i]}")
        
        # The turn moves to the next player
        self.current_player = (self.current_player + 1) % self.n_players

        # If the current player is eliminated, skip their turn and clear their state
        self._advance_to_next_actor()

        # Record whether the current round ended because the deck was exhausted.
        # If only one player is left, the round ended by elimination, even if the deck is also empty.
        round_ended_by_empty_deck = self.left_letters_count == 0 and self.check_only_one_player() is None

        round_info = self.start_turn(self.current_player)

        if round_info is not None:
            winners, next_round_first_player = round_info
            self.current_player = next_round_first_player
            self.end_round(winners=winners)
            info["round winners"] = winners

        info["current player"] = pid
        info["player's action"] = act
        info["next player"] = self.current_player
        info["all card drawn"] = round_ended_by_empty_deck
        
        return 0.0, self.done, info
    
    # -------------------------- get_observation() --------------------------
    def get_observation(self, player_id: int) -> torch.Tensor:

        if self.Player_lives[player_id] == False:
            raise ValueError("We should not get loss player's observation")

        obs = torch.zeros(self.observation_space, dtype=torch.float32)
        p = 0

        # Current card count / Initial card count (continuous/normalized) 1D
        obs[p] = self.left_letters_count / self.original_letters_count
        p += 1

        # Player's hand (0/1 vector) 16D
        hand1 = self.Player_hands[player_id][0]
        hand2 = self.Player_hands[player_id][1]

        # First card one-hot (8D)
        if hand1 != "No":
            idx1 = self.letters_score[hand1] - 1
            obs[p + idx1] = 1.0
        else:
            raise RuntimeError(f"Player hands should have two cards, hand1: {hand1}")
        p += 8

        # Second card one-hot (8D)
        if hand2 != "No":
            idx2 = self.letters_score[hand2] - 1
            obs[p + idx2] = 1.0
        else:
            raise RuntimeError(f"Player hands should have two cards, hand2: {hand2}")
        p += 8

        # Player's memory pool (continuous/normalized) 8D
        pool = self.get_player_memory_pool(player_id=player_id)
        for i, letter_name in enumerate(self.letters_name_order):
            obs[p + i] = pool[letter_name] / 16.0
        p += 8

        max_other = max(self.Player_tokens[j] for j in range(self.n_players) if j != player_id)
        my_tokens = self.Player_tokens[player_id]

        # Current player's distance to victory, the larger the fewer rounds left (continuous/normalized) 1D
        # Capped at 1: in overtime the token count can go above tokens_to_win
        obs[p] = min(my_tokens, self.tokens_to_win) / self.tokens_to_win
        p += 1

        # Player's victory status (0/1 vector) 1D
        obs[p] = 1.0 if my_tokens >= (self.tokens_to_win - 1) else 0.0
        p += 1

        # Player's lead / lead amount (continuous/normalized) 1D
        obs[p] = 0.5 + 0.5 * ((my_tokens - max_other) / self.tokens_to_win)
        p += 1

        # Whether the match is in overtime (0/1) 1D
        obs[p] = 1.0 if self.overtime else 0.0
        p += 1

        # Player's known information (0/1 vector) 9 * n dimensions
        block = len(self.one_hot_letters_with_no)  # 9
        for i in range(self.n_players):
            target = (player_id + i) % self.n_players
            card = self.Player_sure_known[player_id][target]
            base = p + i * block
            if card is None:
                obs[base + 0] = 1.0
            else:
                idx = self.letters_score[card]  # 1..8 (0 是 No)
                obs[base + idx] = 1.0
        p += block * self.n_players

        # Player's known by others (0/1 vector) n - 1 dimensions
        k = 0
        for i in range(1, self.n_players):
            other = (player_id + i) % self.n_players
            obs[p + k] = 1.0 if self.Player_sure_known[other][player_id] is not None else 0.0
            k += 1
        p += (self.n_players - 1)

        # All players' survival status (0/1 vector) n dimensions
        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            obs[p + i] = 1.0 if self.Player_lives[pid] else 0.0
        p += self.n_players

        # All players' protection status (0/1 vector) n dimensions
        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            obs[p + i] = 1.0 if self.Player_protected[pid] else 0.0
        p += self.n_players

        # All players' previously played cards (0/1 vector) 9 * n dimensions
        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            card = self.Player_played[pid]
            base = p + i * block
            if card == "No":
                obs[base + 0] = 1.0
            else:
                idx = self.letters_score[card]  # 1..8 (0 是 No)
                obs[base + idx] = 1.0
        p += block * self.n_players

        # [FIX 3] All players' discard-pile sums (continuous/normalized) n dimensions
        # Public information, used for the tie-break when the deck runs out
        for i in range(self.n_players):
            pid = (player_id + i) % self.n_players
            obs[p + i] = self.Player_discard_sum[pid] / self.total_card_value
        p += self.n_players

        # 3-4 players: cards that each player's hand cannot be (0/1 vector) 8 * n dimensions
        if self.observe_ruled_out:
            for i in range(self.n_players):
                for ruled_out in self.Player_ruled_out[(player_id + i) % self.n_players]:
                    obs[p] = 1.0 if ruled_out else 0.0
                    p += 1

        if p != self.observation_space:
            raise RuntimeError(f"observation_space mismatch: filled={p} expected={self.observation_space}")

        return obs

# Test average steps and time in one match
if __name__ == "__main__":
    import time
    env = LetterEnv(n_players=4, seed=None, verbose=False)
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    start_time = time.time()
    number = 30000
    avg_steps = []
    for i in range(number):
        step = 0
        while not env.done:
            pid = env.current_player
            hand = env.Player_hands[pid]
            obs = env.get_observation(pid)
            legal = env._available_actions(pid, hand[0], hand[1])
            action_idx = env._rng.choice(legal)
            reward, done, infomation = env.step(action_idx)
            step += 1
        avg_steps.append(step)
        if i < number - 1:
            env.reset()
    print(f"Averge steps in one match: {round(sum(avg_steps) / len(avg_steps), 3)}")
    print(f"Cost time: {time.time() - start_time}")
"""
Play Love Letter (2 to 4 players) in the browser. One person plays, the agent takes every other seat.

A small local web server: Python runs the match and the agent, Letter_play.html only shows it.
The page never receives hidden information (the agents' hands, the burn card) before the round is over.
The search agent is offered for 2 players only, because the belief network supports 2 players only.
The server listens on this computer only.

Examples:
    python Letter_play.py                         (opens the browser, stop with Ctrl+C)
    python Letter_play.py --worlds 200            (stronger search, slower moves)
    python Letter_play.py --port 9000 --no_browser
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

from Letter_env import LetterEnv
from Letter_evaluate import FixedPolicy, find_latest_model
from Letter_pimc import get_actor, get_belief, get_policy, make_pimc_policy

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"Guard": "衛兵", "Priest": "神父", "Baron": "男爵", "Handmaid": "侍女", "Prince": "王子", "King": "國王", "Countess": "伯爵夫人", "Princess": "公主"}


class PlayEnv(LetterEnv):
    """The normal environment, which also remembers the discard piles and the end of the last round."""

    def reset_round(self, start_player: int) -> None:
        self.discards: List[List[str]] = [[] for _ in range(self.n_players)]
        super().reset_round(start_player)

    def play_letter(self, player_id: int, card: str) -> None:
        super().play_letter(player_id, card)
        self.discards[player_id].append(card)

    def discard_and_draw_letter(self, player_id: int) -> None:
        self.discards[player_id].append(self.get_hand_card(player_id))
        super().discard_and_draw_letter(player_id)

    def end_round(self, winners: List[int]) -> None:
        # The next round is dealt inside super().end_round(), so keep the final table first
        self.last_round = {
            "winners": list(winners),
            "hands": [[c for c in hand if c != "No"] for hand in self.Player_hands],
            "lives": self.Player_lives.copy(),
            "discards": [pile.copy() for pile in self.discards],
            "sums": self.Player_discard_sum.copy(),
            "face_up": self.face_up_removed.copy(),
            "burn": self.the_remove_card,
            "deck": self.left_letters_count,
        }
        super().end_round(winners)


class Game:
    """One match between the person at the browser and the agents."""

    def __init__(self, model_path: str, belief_path: str, worlds: int):
        """model_path and belief_path are for 2 players, the other models are found in their folders."""
        self.policies: Dict[int, Dict[str, FixedPolicy]] = {n: {"rule": get_policy("rule", "", n)} for n in (2, 3, 4)}
        self.policies[2]["model_argmax"] = get_policy("model_argmax", model_path, 2)
        self.policies[2]["search"] = make_pimc_policy(worlds, "model", model_path, belief_path)
        self.find_models()
        self.version = 0                    # Changes with every move, so an outdated click is refused
        self.new_match("search", True)

    def find_models(self) -> None:
        """Offer the model for 3 and 4 players as soon as its training is finished."""
        for n in (3, 4):
            if "model_argmax" not in self.policies[n]:
                try:
                    path = find_latest_model(os.path.join(HERE, f"{n}_player_models"), n)
                except FileNotFoundError:
                    continue
                self.policies[n]["model_argmax"] = get_policy("model_argmax", path, n)

    def new_match(self, agent: str, you_first: bool, n_players: int = 2, seed: Optional[int] = None) -> None:
        if n_players not in self.policies:
            raise ValueError("只支援 2 到 4 人")
        if agent not in self.policies[n_players]:
            raise ValueError("這個人數沒有這個對手")
        self.agent = agent
        self.rng = random.Random(seed)
        self.you = 0 if you_first else self.rng.randrange(1, n_players)     # Seat 0 starts the first round
        self.order = [(self.you + k) % n_players for k in range(n_players)]  # Turn order, you first
        self.names = {pid: "你" if k == 0 else "AI" if n_players == 2 else "AI" + "甲乙丙"[k - 1] for k, pid in enumerate(self.order)}
        self.env = PlayEnv(n_players=n_players, seed=self.rng.getrandbits(32), verbose=False)
        self.result: Optional[Dict] = None  # Set between the end of a round and the next round
        self.round = 1
        self.log: List[Dict] = [{"who": "round", "text": "第 1 回合"}]
        self.version += 1

    def turn(self) -> str:
        if self.result is not None:
            return "match_over" if self.env.done else "round_over"
        return "you" if self.env.current_player == self.you else "ai"

    def legal(self) -> List[int]:
        pid = self.env.current_player
        return self.env._available_actions(pid, *self.env.Player_hands[pid])

    def play(self, action: int) -> None:
        if self.turn() != "you" or action not in self.legal():
            raise ValueError("現在不能這樣出牌")
        self._step(action)

    def ai_move(self) -> None:
        if self.turn() != "ai":
            raise ValueError("現在不是 AI 的回合")
        policy = self.policies[self.env.n_players][self.agent]
        self._step(policy(self.env, self.env.current_player, self.legal(), self.rng))

    def next_round(self) -> None:
        if self.turn() != "round_over":
            raise ValueError("這一回合還沒結束")
        self.result = None
        self.round += 1
        self.version += 1
        self.log.append({"who": "round", "text": f"第 {self.round} 回合"})

    def _step(self, action: int) -> None:
        env, pid = self.env, self.env.current_player
        text = self._describe(pid, env._decode_action(pid, action))
        _, _, info = env.step(action)
        self.log.append({"who": "you" if pid == self.you else "ai", "text": text})
        if info["round winners"] is not None:
            self._finish_round(info["all card drawn"])
        self.version += 1

    def _describe(self, pid: int, act: Dict) -> str:
        """What you see of a move at the table. Call it before the move is made."""
        env = self.env
        me, card, target, guess = self.names[pid], act["card"], act["target"], act["guess"]
        text = f"{me}打出{NAMES[card]}"
        if card == "Handmaid":
            return f"{text}，到下次行動前不會被指定"
        if card == "Countess":
            return text
        if card == "Princess":
            return f"{text}，直接出局"
        if target is None:
            return f"{text}，{self.names[1 - pid] if env.n_players == 2 else '其他人都'}受侍女保護，沒有效果"

        hand = env.Player_hands[pid].copy()
        hand.remove(card)
        kept, theirs, other = hand[0], env.get_hand_card(target), self.names[target]
        if card == "Guard":
            return f"{text}，猜{other}是{NAMES[guess]}，" + (f"猜中了，{other}出局" if guess == theirs else "沒猜中")
        if card == "Priest":
            return f"{text}，看了{other}的手牌" + (f"：{NAMES[theirs]}" if pid == self.you else "")
        if card == "Baron":
            mine, his = env.letters_score[kept], env.letters_score[theirs]
            involved = self.you in (pid, target)
            if mine == his:
                return f"{text}，和{other}比大小，平手" + (f"，都是{NAMES[kept]}" if involved else "")
            loser, dropped = (other, theirs) if mine > his else (me, kept)
            if involved:
                return f"{text}比大小，{me}是{NAMES[kept]}，{other}是{NAMES[theirs]}，{loser}出局"
            return f"{text}，和{other}比大小，{loser}出局，亮出{NAMES[dropped]}"     # The winner's card stays secret
        if card == "Prince":
            who, dropped = (me, kept) if target == pid else (other, theirs)
            if dropped == "Princess":
                return f"{text}，{who}棄掉公主，出局"
            return f"{text}，{who}棄掉{NAMES[dropped]}並重抽"
        return f"{text}，和{other}交換手牌"      # King

    def _finish_round(self, deck_empty: bool) -> None:
        last, score = self.env.last_round, self.env.letters_score
        winners = [pid for pid in self.order if pid in last["winners"]]
        names = "和".join(self.names[pid] for pid in winners)
        alive = [pid for pid in self.order if last["lives"][pid]]
        if deck_empty:
            reason = "牌堆抽完，比較手牌大小"
            best = max(score[last["hands"][pid][0]] for pid in alive)
            tied = [pid for pid in alive if score[last["hands"][pid][0]] == best]
            if len(tied) > 1:
                reason += "；最大的手牌相同，再比棄牌點數總和（" + "，".join(f"{self.names[pid]} {last['sums'][pid]}" for pid in tied) + "）"
        elif self.env.n_players == 2:
            reason = f"{self.names[1 - alive[0]]}出局了"
        else:
            reason = "其他人都出局了" if alive[0] == self.you else f"只剩{self.names[alive[0]]}還在場上"
        if self.env.done:
            title = f"{self.names[self.env.game_winner]}贏得整場比賽"
        elif len(winners) > 1:
            title = f"這回合平手，{names}各得 1 分"
        else:
            title = f"這回合{names}贏了"
        self.result = {"title": title, "reason": reason, "burn": last["burn"]}
        self.log.append({"who": "round", "text": f"{reason}。{names}{'各' if len(winners) > 1 else ''}得 1 分"})

    def view(self) -> Dict:
        """Everything the person may see. Players are listed in turn order, you are number 0."""
        env, you, turn = self.env, self.you, self.turn()
        over = self.result is not None
        last = env.last_round if over else None         # The final table of the finished round
        out = {
            "version": self.version, "turn": turn, "agent": self.agent, "round": self.round, "target": env.tokens_to_win,
            "agents": {n: list(policies) for n, policies in self.policies.items()},
            "overtime": env.overtime, "log": self.log, "result": self.result, "actions": [], "unseen": None,
            "current": None if over else self.order.index(env.current_player),
            "deck": last["deck"] if over else env.left_letters_count,
            "face_up": last["face_up"] if over else env.face_up_removed,
            "players": [],
        }
        for pid in self.order:
            alive = (last["lives"] if over else env.Player_lives)[pid]
            player = {"name": self.names[pid], "tokens": env.Player_tokens[pid], "alive": alive, "hand": None,
                      "discards": (last["discards"] if over else env.discards)[pid],
                      "sum": (last["sums"] if over else env.Player_discard_sum)[pid],
                      "protected": not over and alive and env.Player_protected[pid], "known": None, "known_by": [], "known_card": None}
            if over or pid == you or not alive:         # Hands are open after the round and after an elimination
                player["hand"] = last["hands"][pid] if over else [c for c in env.Player_hands[pid] if c != "No"]
            else:
                player["known"] = env.Player_sure_known[you][pid]
            if pid == you and not over:
                player["known_by"] = [self.names[o] for o in self.order if env.Player_sure_known[o][you] is not None]
                player["known_card"] = next((env.Player_sure_known[o][you] for o in self.order if env.Player_sure_known[o][you] is not None), None)
            out["players"].append(player)
        if over:
            return out

        # Once you are out, your own hand is already part of the public cards
        out["unseen"] = env.get_player_memory_pool(you) if env.Player_lives[you] else env.Public_memory
        if turn == "you":
            for action in self.legal():
                act = env._decode_action(you, action)
                target = None if act["target"] is None else self.order.index(act["target"])
                out["actions"].append({"id": action, "card": act["card"], "target": target, "guess": act["guess"]})
        return out


def make_handler(game: Game, lock: threading.Lock, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Dict) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _allowed(self) -> bool:
            """Other web sites open in the browser must not be able to use this server."""
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self._json(403, {"error": "forbidden"})
            return False

        def do_GET(self) -> None:
            if not self._allowed():
                return
            if self.path == "/":
                with open(os.path.join(HERE, "Letter_play.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with lock:
                    game.find_models()
                    self._json(200, game.view())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._allowed():
                return
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                self._json(415, {"error": "JSON only"})
                return
            with lock:
                try:
                    data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                    if self.path == "/api/new":
                        game.new_match(str(data["agent"]), bool(data["you_first"]), int(data["n_players"]))
                    elif data["version"] != game.version:
                        raise ValueError("畫面不是最新狀態，已重新整理")
                    elif self.path == "/api/play":
                        game.play(int(data["action"]))
                    elif self.path == "/api/ai":
                        game.ai_move()
                    elif self.path == "/api/next":
                        game.next_round()
                    else:
                        self._json(404, {"error": "not found"})
                        return
                    self._json(200, game.view())
                except (ValueError, KeyError, TypeError) as e:
                    self._json(400, {"error": str(e), "state": game.view()})

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="Play Love Letter against the agent in the browser.")
    p.add_argument("--model", type=str, default="", help="Policy checkpoint for 2 players (default: newest finished shared model).")
    p.add_argument("--belief", type=str, default=os.path.join(HERE, "2_player_models", "belief_2p_mixed.pt"), help="Belief network of the search agent (2 players).")
    p.add_argument("--worlds", type=int, default=50, help="Possible worlds per decision of the search agent.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no_browser", action="store_true")
    args = p.parse_args()
    if args.worlds < 1:
        p.error("--worlds must be at least 1.")

    model_path = args.model or find_latest_model(os.path.join(HERE, "2_player_models"), 2)
    get_actor(model_path, 2)                # Load now, so that the first move is not slow
    get_belief(args.belief)
    game = Game(model_path, args.belief, args.worlds)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(game, threading.Lock(), args.port))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Model: {model_path}\nBelief network: {args.belief}\nOpen {url}  (stop with Ctrl+C)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

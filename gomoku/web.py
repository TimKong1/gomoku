"""Local web interface for playing games with the Python rules engine."""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from .batch import BatchObservation
from .engine import BLACK, GomokuEnv
from .policies import POLICIES
from .records import GameStore


BOARD_SIZE = 15
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class RequestError(Exception):
    def __init__(self, status: HTTPStatus, message: str, game: dict | None = None):
        super().__init__(message)
        self.status = status
        self.game = game


@dataclass
class Game:
    black: str
    white: str
    game_id: str = field(default_factory=lambda: uuid4().hex)
    env: GomokuEnv = field(default_factory=lambda: GomokuEnv(BOARD_SIZE))
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    moves: list[int] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)

    @property
    def recorded(self) -> bool:
        return "human" in (self.black, self.white)

    def snapshot(self) -> dict:
        return {
            "id": self.game_id,
            "size": BOARD_SIZE,
            "board": self.env.board.tolist(),
            "black": self.black,
            "white": self.white,
            "to_play": self.env.to_play,
            "winner": self.env.winner,
            "terminated": self.env.terminated,
            "ply": self.env.ply,
            "last_move": self.env.last_move,
            "winning_line": list(self.env.winning_line),
            "moves": self.moves.copy(),
            "recorded": self.recorded,
        }


class GameService:
    def __init__(self, db_path: str | Path):
        self.store = GameStore(db_path)
        self.games: dict[str, Game] = {}
        self.lock = Lock()

    def create(self, body: dict) -> dict:
        black, white = body.get("black"), body.get("white")
        seats = ("human", *POLICIES)
        if black not in seats or white not in seats:
            raise RequestError(HTTPStatus.BAD_REQUEST, "请选择有效的黑白双方。")
        game = Game(black, white)
        if game.recorded:
            self.store.create_game(game.game_id, BOARD_SIZE, black, white)
        with self.lock:
            self.games[game.game_id] = game
        return game.snapshot()

    def find(self, game_id: str) -> Game:
        with self.lock:
            game = self.games.get(game_id)
        if game is None:
            raise RequestError(HTTPStatus.NOT_FOUND, "棋局已失效，请开始一局新棋。")
        return game

    def get(self, game_id: str) -> dict:
        game = self.find(game_id)
        with game.lock:
            return game.snapshot()

    def step(self, game_id: str, body: dict, *, ai: bool) -> dict:
        game = self.find(game_id)
        with game.lock:
            env = game.env
            ply = body.get("ply")
            if type(ply) is not int:
                raise RequestError(HTTPStatus.BAD_REQUEST, "缺少有效的回合编号。")
            if ply != env.ply or env.terminated:
                raise RequestError(HTTPStatus.CONFLICT, "棋局状态已更新。", game.snapshot())
            seat = game.black if env.to_play == BLACK else game.white
            if (seat != "human") != ai:
                raise RequestError(HTTPStatus.CONFLICT, "当前回合由另一方落子。", game.snapshot())

            observation = env.observe()
            if ai:
                rng = copy.deepcopy(game.rng)
                batch = BatchObservation(
                    board=observation.board[None],
                    action_mask=observation.action_mask[None],
                    to_play=np.array([observation.to_play], dtype=np.int8),
                )
                action = int(POLICIES[seat](batch, [rng])[0])
            else:
                action = body.get("action")
                mask = observation.action_mask
                if type(action) is not int or not 0 <= action < mask.size or not mask[action]:
                    raise RequestError(HTTPStatus.BAD_REQUEST, "请在空的交叉点落子。")

            updated = env.copy()
            result = updated.step(action)
            if game.recorded:
                self.store.append_move(
                    game.game_id, updated.ply, action, result.actor, result.winner
                )
            game.env = updated
            game.moves.append(action)
            if ai:
                game.rng = rng
            return game.snapshot()


def create_server(host: str, port: int, db_path: str | Path) -> ThreadingHTTPServer:
    service = GameService(db_path)
    assets = files("gomoku").joinpath("static")

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            self.send_content(status, body, "application/json; charset=utf-8")

        def parse_body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError) as exc:
                raise RequestError(HTTPStatus.BAD_REQUEST, "请求的数据格式有误。") from exc
            if not isinstance(data, dict):
                raise RequestError(HTTPStatus.BAD_REQUEST, "请求的数据格式有误。")
            return data

        def execute(self, operation, *args, status=HTTPStatus.OK, **kwargs) -> None:
            try:
                payload = operation(*args, **kwargs)
            except RequestError as exc:
                payload = {"error": str(exc)}
                if exc.game is not None:
                    payload["game"] = exc.game
                status = exc.status
            except Exception:
                logging.exception("Game request failed")
                status = HTTPStatus.INTERNAL_SERVER_ERROR
                payload = {"error": "棋局操作失败，请重试。"}
            self.send_json(status, payload)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in STATIC_FILES:
                name, content_type = STATIC_FILES[path]
                self.send_content(HTTPStatus.OK, assets.joinpath(name).read_bytes(), content_type)
                return
            parts = path.split("/")
            if len(parts) == 4 and parts[1:3] == ["api", "games"]:
                self.execute(service.get, parts[3])
                return
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "找不到此页面。"})

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/games":
                self.execute(lambda: service.create(self.parse_body()), status=HTTPStatus.CREATED)
                return
            parts = path.split("/")
            if len(parts) == 5 and parts[1:3] == ["api", "games"] and parts[4] in {"move", "ai"}:
                self.execute(lambda: service.step(parts[3], self.parse_body(), ai=parts[4] == "ai"))
                return
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "找不到此操作。"})

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str, port: int, db_path: str | Path) -> None:
    with create_server(host, port, db_path) as server:
        print(f"五子棋研究室  http://{host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

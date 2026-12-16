"""Persist browser games move by move and replay them for training export."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from itertools import groupby
from pathlib import Path

from .dataset import Episode, TrainingMove
from .engine import BLACK, GomokuEnv

DEFAULT_DB = Path("data/games.sqlite3")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    id TEXT PRIMARY KEY,
    board_size INTEGER NOT NULL,
    black TEXT NOT NULL,
    white TEXT NOT NULL,
    ply INTEGER NOT NULL DEFAULT 0,
    winner INTEGER CHECK (winner IN (-1, 0, 1))
);

CREATE TABLE IF NOT EXISTS moves (
    game_id TEXT NOT NULL REFERENCES games(id),
    ply INTEGER NOT NULL,
    action INTEGER NOT NULL,
    actor INTEGER NOT NULL CHECK (actor IN (-1, 1)),
    PRIMARY KEY (game_id, ply)
);
"""


class GameStore:
    def __init__(self, path: str | Path = DEFAULT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.row_factory = sqlite3.Row
        return connection

    def create_game(self, game_id: str, size: int, black: str, white: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO games (id, board_size, black, white) VALUES (?, ?, ?, ?)",
                (game_id, size, black, white),
            )

    def append_move(self, game_id: str, ply: int, action: int, actor: int, winner: int | None) -> None:
        """Commit the legal move and any terminal outcome in a single transaction."""
        with closing(self._connect()) as connection, connection:
            updated = connection.execute(
                "UPDATE games SET ply = ?, winner = ? WHERE id = ? AND ply = ? AND winner IS NULL",
                (ply, winner, game_id, ply - 1),
            )
            if updated.rowcount != 1:
                raise ValueError("棋谱不存在、已结束或落子序号已过期")
            connection.execute(
                "INSERT INTO moves (game_id, ply, action, actor) VALUES (?, ?, ?, ?)",
                (game_id, ply, action, actor),
            )

    def read_episodes(self, *, size: int = 15, include_incomplete: bool = False) -> list[Episode]:
        """Read a consistent snapshot even when the browser is still playing."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT games.id, games.black, games.white, games.winner,
                       moves.ply, moves.action, moves.actor
                FROM games JOIN moves ON games.id = moves.game_id
                WHERE games.board_size = ? AND (? OR games.winner IS NOT NULL)
                ORDER BY games.rowid, moves.ply
                """,
                (size, include_incomplete),
            )
            return [
                self._replay(game_id, group, size)
                for game_id, group in groupby(rows, key=lambda row: row["id"])
            ]

    @staticmethod
    def _replay(game_id: str, rows, size: int) -> Episode:
        env = GomokuEnv(size)
        observation = env.reset()
        moves = []
        winner = None

        for row in rows:
            if row["ply"] != len(moves) + 1 or row["actor"] != observation.to_play:
                raise ValueError(f"棋谱 {game_id} 的落子顺序有误")
            seat = row["black"] if row["actor"] == BLACK else row["white"]
            controller = "human" if seat == "human" else "ai"
            policy_name = seat if controller == "ai" else ""
            moves.append(TrainingMove(observation, row["action"], controller, policy_name))
            observation = env.step(row["action"]).observation
            winner = row["winner"]

        if env.winner != winner:
            raise ValueError(f"棋谱 {game_id} 的结果与落子记录不一致")
        return Episode(game_id, tuple(moves), winner)

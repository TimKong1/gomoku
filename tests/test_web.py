from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gomoku.web import GameService, RequestError


class GameServiceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.service = GameService(Path(directory.name) / "games.sqlite3")

    def test_concurrent_moves_for_same_ply_commit_once(self):
        game_id = self.service.create({"black": "human", "white": "human"})["id"]

        def move(action):
            try:
                return self.service.step(game_id, {"ply": 0, "action": action}, ai=False)
            except RequestError as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(move, (112, 113)))

        conflicts = [result for result in results if isinstance(result, RequestError)]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].status, HTTPStatus.CONFLICT)
        self.assertEqual(conflicts[0].game["ply"], 1)
        episode, = self.service.store.read_episodes(include_incomplete=True)
        self.assertEqual(len(episode.moves), 1)
        self.assertEqual(episode.moves[0].action, conflicts[0].game["last_move"])

    def test_recording_failure_leaves_game_ready_to_retry(self):
        game = self.service.create({"black": "human", "white": "random"})
        move = {"ply": 0, "action": 112}
        with patch.object(self.service.store, "append_move", side_effect=OSError("database write failed")):
            with self.assertRaises(OSError):
                self.service.step(game["id"], move, ai=False)

        self.assertEqual(self.service.get(game["id"]), game)
        self.assertEqual(self.service.store.read_episodes(include_incomplete=True), [])
        self.assertEqual(self.service.step(game["id"], move, ai=False)["moves"], [112])

    def test_pure_ai_game_uses_policy_without_recording(self):
        game = self.service.create({"black": "heuristic", "white": "random"})
        self.assertFalse(game["recorded"])
        with self.assertRaises(RequestError) as rejected:
            self.service.step(game["id"], {"ply": 0, "action": 0}, ai=False)
        self.assertEqual(rejected.exception.status, HTTPStatus.CONFLICT)
        updated = self.service.step(game["id"], {"ply": 0}, ai=True)
        self.assertEqual(updated["last_move"], 112)
        self.assertEqual(self.service.store.read_episodes(include_incomplete=True), [])

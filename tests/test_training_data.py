from __future__ import annotations

import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gomoku import BatchGomokuEnv, GomokuEnv, collect_self_play, dataset_arrays, random_policy, save_dataset
from gomoku.records import GameStore


class TrainingDataTests(unittest.TestCase):
    def test_selfplay_reproducibility_and_actor_targets(self):
        parent_pid = os.getpid()

        def policy(observation, rngs):
            self.assertEqual(os.getpid(), parent_pid)
            return random_policy(observation, rngs)

        results = []
        for workers in (0, 2):
            with BatchGomokuEnv(3, size=7, workers=workers) as env:
                episodes = collect_self_play(env, policy, 7, seed=42, policy_name="random")
            data = dataset_arrays(episodes, 7)
            results.append(data)
            self.assertEqual(len(episodes), 7)
            self.assertTrue(data["outcome_valid"].all())
            self.assertTrue(data["action_masks"][np.arange(len(data["actions"])), data["actions"]].all())
            for game, start, end in zip(episodes, data["episode_offsets"][:-1], data["episode_offsets"][1:]):
                self.assertIsNotNone(game.winner)
                np.testing.assert_array_equal(data["value_targets"][start:end], game.winner * data["actors"][start:end])
                self.assertEqual(data["terminated"][start:end].sum(), 1)
                self.assertTrue(data["terminated"][end - 1])
                self.assertEqual(data["rewards"][end - 1], int(game.winner != 0))

        for name in results[0]:
            np.testing.assert_array_equal(results[0][name], results[1][name], err_msg=name)

    def test_durable_replay_and_incomplete_outcomes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "games.sqlite3")
            store = GameStore(path)
            store.create_game("two-humans", 15, "human", "human")
            store.create_game("human-ai", 15, "heuristic", "human")

            complete = (0, 15, 1, 16, 2, 17, 3, 18, 4)
            for game_id, actions in (("two-humans", complete), ("human-ai", (112, 113))):
                env = GomokuEnv()
                for ply, action in enumerate(actions, start=1):
                    result = env.step(action)
                    store.append_move(game_id, ply, action, result.actor, result.winner)

            reopened = GameStore(path)
            finished = reopened.read_episodes()
            self.assertEqual([game.episode_id for game in finished], ["two-humans"])

            games = reopened.read_episodes(include_incomplete=True)
            output = Path(directory, "training.npz")
            save_dataset(output, games, size=15)
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(data["observations"].shape, (11, 2, 15, 15))
                self.assertEqual(data["episode_offsets"].tolist(), [0, 9, 11])
                self.assertEqual(data["value_targets"][:9].tolist(), [1, -1] * 4 + [1])
                self.assertEqual(data["controllers"][-2:].tolist(), ["ai", "human"])
                self.assertEqual(data["policy_names"][-2:].tolist(), ["heuristic", ""])
                self.assertEqual(data["outcome_valid"][-2:].tolist(), [False, False])
                self.assertEqual(data["terminated"][-2:].tolist(), [False, False])
                self.assertEqual(data["observations"][-1, 1, 7, 7], 1)
                self.assertFalse(data["action_masks"][-1, 112])
                self.assertTrue(data["action_masks"][-1, 113])

    def test_failed_move_transaction_keeps_expected_ply(self):
        with TemporaryDirectory() as directory:
            store = GameStore(Path(directory, "games.sqlite3"))
            store.create_game("game", 15, "human", "random")
            with self.assertRaises(sqlite3.IntegrityError):
                store.append_move("game", 1, 0, 0, None)
            store.append_move("game", 1, 0, 1, None)
            with self.assertRaises(ValueError):
                store.append_move("game", 1, 1, 1, None)
            episodes = store.read_episodes(include_incomplete=True)
            self.assertEqual([move.action for move in episodes[0].moves], [0])

    def test_empty_data_has_consistent_shapes(self):
        data = dataset_arrays([], 15)
        self.assertEqual(data["episode_offsets"].tolist(), [0])
        self.assertEqual(data["observations"].shape, (0, 2, 15, 15))
        self.assertEqual(data["action_masks"].shape, (0, 225))
        self.assertEqual(data["controllers"].dtype.kind, "U")

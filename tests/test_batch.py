import unittest

import numpy as np

from gomoku.batch import BatchGomokuEnv
from gomoku.engine import BLACK, WHITE
from gomoku.policies import heuristic_policy, random_policy


class BatchGomokuEnvTests(unittest.TestCase):
    def assert_same_observation(self, first, second):
        np.testing.assert_array_equal(first.board, second.board)
        np.testing.assert_array_equal(first.action_mask, second.action_mask)
        np.testing.assert_array_equal(first.to_play, second.to_play)

    def test_subset_step_and_partial_reset_keep_slot_order(self):
        with BatchGomokuEnv(3, size=5) as batch:
            start = batch.reset()
            self.assertEqual(start.board.shape, (3, 2, 5, 5))
            self.assertEqual(start.action_mask.shape, (3, 25))
            result = batch.step([14, 3], indices=[2, 0])
            self.assertEqual(result.actor.tolist(), [BLACK, BLACK])
            self.assertEqual(result.observation.to_play.tolist(), [WHITE, WHITE])
            self.assertFalse(result.observation.action_mask[0, 14])
            self.assertFalse(result.observation.action_mask[1, 3])

            for action in (0, 5, 1, 6, 2, 7, 3, 8, 4):
                terminal = batch.step([action], indices=[1])
            self.assertEqual(terminal.winner, (BLACK,))
            self.assertEqual(terminal.reward.tolist(), [1])
            self.assertEqual(terminal.terminated.tolist(), [True])
            self.assertFalse(terminal.observation.action_mask.any())
            self.assertFalse(batch.observe([1]).action_mask.any())

            before = batch.observe([2, 0])
            with self.assertRaises(ValueError):
                batch.step([4, 24], indices=[0, 1])
            self.assert_same_observation(before, batch.observe([2, 0]))
            self.assertTrue(batch.reset([1]).action_mask.all())
            self.assert_same_observation(before, batch.observe([2, 0]))
            self.assertEqual(batch.observe().to_play.tolist(), [WHITE, BLACK, WHITE])

    def test_invalid_batches_leave_every_slot_unchanged(self):
        with BatchGomokuEnv(2, size=5) as batch:
            batch.step([0, 10])
            before = batch.observe()
            invalid = (
                ([1, 10], None),
                ([1, 25], None),
                ([1], None),
                ([1, 2], [0, 0]),
                ([1], [-1]),
                ([True], [0]),
                ([1.0], [0]),
            )
            for actions, indices in invalid:
                with self.subTest(actions=actions, indices=indices), self.assertRaises(ValueError):
                    batch.step(actions, indices=indices)
                self.assert_same_observation(before, batch.observe())
            with self.assertRaises(ValueError):
                batch.reset([0, 2])
            self.assert_same_observation(before, batch.observe())

            before.action_mask[:] = True
            with self.assertRaises(ValueError):
                batch.step([0], indices=[0])
            self.assertEqual(batch.reset([]).board.shape, (0, 2, 5, 5))
            self.assertEqual(batch.step([], []).winner, ())

    def test_worker_and_local_batches_agree(self):
        with BatchGomokuEnv(3, size=5) as local, BatchGomokuEnv(3, size=5, workers=2) as remote:
            self.assert_same_observation(local.reset(), remote.reset())
            for action in (0, 5, 1, 6, 2, 7, 3, 8, 4):
                expected = local.step([action, action], [2, 1])
                actual = remote.step([action, action], [2, 1])
                self.assert_same_observation(expected.observation, actual.observation)
                np.testing.assert_array_equal(expected.actor, actual.actor)
                np.testing.assert_array_equal(expected.reward, actual.reward)
                np.testing.assert_array_equal(expected.terminated, actual.terminated)
                self.assertEqual(expected.winner, actual.winner)
            with self.assertRaises(ValueError):
                remote.step([0, 24], [0, 1])
            self.assert_same_observation(local.observe(), remote.observe())
            self.assert_same_observation(local.reset([2]), remote.reset([2]))
            self.assert_same_observation(local.observe([2, 1, 0]), remote.observe([2, 1, 0]))

        remote.close()
        with self.assertRaises(RuntimeError):
            remote.observe()

    def test_worker_disconnect_closes_batch(self):
        with BatchGomokuEnv(2, size=5, workers=2) as batch:
            batch.observe()
            _, failed = batch._processes[1]
            failed.terminate()
            failed.join()
            with self.assertRaisesRegex(RuntimeError, "worker 1 disconnected"):
                batch.step([0, 1])
            self.assertEqual(batch._processes, [])
            with self.assertRaisesRegex(RuntimeError, "environment is closed"):
                batch.observe([0])

    def test_baselines_respect_legal_moves_and_heuristic_prioritizes_threats(self):
        with BatchGomokuEnv(2, size=5) as batch:
            for col, quiet_move in enumerate((10, 12, 14, 17)):
                batch.step([col, quiet_move])
                batch.step([20 + col, 20 + col])
            positions = batch.observe()
            rngs = [np.random.default_rng(3), np.random.default_rng(4)]
            choices = heuristic_policy(positions, rngs)
            self.assertEqual(choices.tolist(), [4, 24])
            self.assertEqual(choices.dtype, np.int64)
            random_choices = random_policy(positions, rngs)
            self.assertTrue(positions.action_mask[np.arange(2), random_choices].all())


if __name__ == "__main__":
    unittest.main()

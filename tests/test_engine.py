import unittest

import numpy as np

from gomoku.engine import BLACK, EMPTY, WHITE, GomokuEnv


class GomokuEnvTests(unittest.TestCase):
    def test_wins_in_each_direction(self):
        lines = (
            (0, 1, 2, 3, 4),
            (0, 9, 18, 27, 36),
            (0, 10, 20, 30, 40),
            (8, 16, 24, 32, 40),
        )
        for line in lines:
            with self.subTest(line=line):
                game = GomokuEnv(9)
                for black, white in zip(line[:-1], (80, 78, 76, 74), strict=True):
                    self.assertFalse(game.step(black).terminated)
                    self.assertFalse(game.step(white).terminated)
                result = game.step(line[-1])
                self.assertEqual(result.actor, BLACK)
                self.assertEqual(result.reward, 1)
                self.assertTrue(result.terminated)
                self.assertEqual(result.winner, BLACK)
                self.assertEqual(result.observation.to_play, WHITE)
                self.assertFalse(result.observation.action_mask.any())
                self.assertEqual(game.winning_line, line)

    def test_overline_and_white_win(self):
        game = GomokuEnv(7)
        for black, white in zip((0, 1, 2, 4, 5), (48, 46, 44, 42, 41), strict=True):
            game.step(black)
            game.step(white)
        self.assertEqual(game.step(3).winner, BLACK)
        self.assertEqual(game.winning_line, (0, 1, 2, 3, 4, 5))

        game.reset()
        for black, white in zip((0, 2, 4, 6, 8), (42, 43, 44, 45, 46), strict=True):
            game.step(black)
            result = game.step(white)
        self.assertTrue(result.terminated)
        self.assertEqual((result.actor, result.reward, result.winner), (WHITE, 1, WHITE))
        self.assertEqual(result.observation.to_play, BLACK)

    def test_full_board_draw_and_last_move_win(self):
        for rows, last, expected in (
            (("BWBWB", "BWBWB", "WBWBW", "WBWBW", "BWBWB"), 24, EMPTY),
            (("BBBBB", "WWBWB", "WWWBW", "WBWBW", "BWBWB"), 2, BLACK),
        ):
            with self.subTest(expected=expected):
                game = GomokuEnv(5)
                colors = "".join(rows)
                black = [action for action, color in enumerate(colors) if color == "B" and action != last]
                white = [action for action, color in enumerate(colors) if color == "W"]
                for first, second in zip(black, white, strict=True):
                    game.step(first)
                    self.assertFalse(game.step(second).terminated)
                result = game.step(last)
                self.assertEqual(game.ply, 25)
                self.assertTrue(result.terminated)
                self.assertEqual(result.winner, expected)
                self.assertEqual(result.reward, int(expected == BLACK))
                self.assertFalse(result.observation.action_mask.any())

    def test_observation_orientation_and_snapshot_isolation(self):
        game = GomokuEnv(7)
        initial = game.observe()
        result = game.step(np.int64(10))
        self.assertEqual(result.reward, 0)
        self.assertIsNone(result.winner)
        self.assertEqual(result.observation.board.dtype, np.uint8)
        self.assertEqual(result.observation.action_mask.dtype, np.bool_)
        self.assertEqual(result.actor, BLACK)
        self.assertEqual(result.observation.to_play, WHITE)
        self.assertEqual(result.observation.board[:, 1, 3].tolist(), [0, 1])
        self.assertFalse(result.observation.action_mask[10])
        self.assertFalse(initial.board.any())
        self.assertTrue(initial.action_mask.all())

        result.observation.action_mask[:] = True
        result.observation.board[:] = 0
        absolute_board = game.board
        absolute_board[:] = 0
        self.assertEqual(game.board[1, 3], BLACK)
        self.assertFalse(game.observe().action_mask[10])

        staged = game.copy()
        self.assertEqual(staged.last_move, 10)
        reply = staged.step(11)
        self.assertEqual(reply.observation.board[:, 1, 3].tolist(), [1, 0])
        self.assertEqual(reply.observation.board[:, 1, 4].tolist(), [0, 1])
        self.assertEqual(game.board[1, 4], EMPTY)
        self.assertEqual(game.ply, 1)

    def test_illegal_moves_do_not_mutate_game(self):
        game = GomokuEnv(5)
        game.step(0)
        expected = game.board
        for action in (0, -1, 25, 1.0, True, np.bool_(False), "1"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                game.step(action)
            np.testing.assert_array_equal(game.board, expected)
            self.assertEqual((game.ply, game.to_play, game.last_move), (1, WHITE, 0))
        for action in (5, 1, 6, 2, 7, 3, 8, 4):
            game.step(action)
        with self.assertRaises(ValueError):
            game.step(24)
        self.assertEqual(game.last_move, 4)
        self.assertEqual(game.ply, 9)
        self.assertTrue(game.reset().action_mask.all())
        self.assertIsNone(game.winner)
        self.assertEqual(game.winning_line, ())


if __name__ == "__main__":
    unittest.main()

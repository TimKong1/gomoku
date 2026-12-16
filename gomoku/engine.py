"""Rules and single-game environment for freestyle Gomoku."""

from dataclasses import dataclass
from operator import index

import numpy as np

BLACK = 1
WHITE = -1
EMPTY = 0

_WIN_LENGTH = 5
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass(frozen=True)
class Observation:
    """A position from the perspective of the player to move."""

    board: np.ndarray
    action_mask: np.ndarray
    to_play: int


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    actor: int
    reward: int
    terminated: bool
    winner: int | None


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


class GomokuEnv:
    """Alternating-turn environment with row-major actions and no forbidden moves.

    The observation has two uint8 planes: stones of the player to move,
    then stones of their opponent. Valid moves flip the perspective, including
    the final move. A winning move earns +1 for its actor, and all other
    moves earn 0. Use ``winner`` to assign outcomes to both players.
    """

    def __init__(self, size: int = 15) -> None:
        self._size = _integer(size, "size")
        if self._size < _WIN_LENGTH:
            raise ValueError(f"size must be at least {_WIN_LENGTH}")
        self._board = np.zeros((self._size, self._size), dtype=np.int8)
        self._clear()

    @property
    def size(self) -> int:
        return self._size

    @property
    def board(self) -> np.ndarray:
        """Return a copy of the board in absolute black/white coordinates."""
        return self._board.copy()

    @property
    def to_play(self) -> int:
        return self._to_play

    @property
    def winner(self) -> int | None:
        return self._winner

    @property
    def terminated(self) -> bool:
        return self._winner is not None

    @property
    def ply(self) -> int:
        return self._ply

    @property
    def last_move(self) -> int | None:
        return self._last_move

    @property
    def winning_line(self) -> tuple[int, ...]:
        return self._winning_line

    def _clear(self) -> None:
        self._board.fill(EMPTY)
        self._to_play = BLACK
        self._winner: int | None = None
        self._ply = 0
        self._last_move: int | None = None
        self._winning_line: tuple[int, ...] = ()

    def reset(self) -> Observation:
        self._clear()
        return self.observe()

    def observe(self) -> Observation:
        planes = np.stack((self._board == self._to_play, self._board == -self._to_play))
        legal = self._board.ravel() == EMPTY
        if self.terminated:
            legal.fill(False)
        return Observation(planes.astype(np.uint8), legal, self._to_play)

    def copy(self) -> "GomokuEnv":
        game = GomokuEnv(self._size)
        game._board[:] = self._board
        game._to_play = self._to_play
        game._winner = self._winner
        game._ply = self._ply
        game._last_move = self._last_move
        game._winning_line = self._winning_line
        return game

    def step(self, action: int) -> StepResult:
        if self.terminated:
            raise ValueError("the game has ended, reset before stepping again")
        action = _integer(action, "action")
        if not 0 <= action < self._board.size:
            raise ValueError("action is outside the board")
        row, col = divmod(action, self._size)
        if self._board[row, col] != EMPTY:
            raise ValueError("cell is occupied")

        actor = self._to_play
        self._board[row, col] = actor
        self._last_move = action
        self._ply += 1
        self._winning_line = self._find_winning_line(row, col, actor)
        reward = int(bool(self._winning_line))
        if self._winning_line:
            self._winner = actor
        elif self._ply == self._board.size:
            self._winner = EMPTY
        self._to_play = -actor
        return StepResult(self.observe(), actor, reward, self.terminated, self._winner)

    def _find_winning_line(self, row: int, col: int, actor: int) -> tuple[int, ...]:
        for dr, dc in _DIRECTIONS:
            before = self._matching_stones(row, col, -dr, -dc, actor)
            after = self._matching_stones(row, col, dr, dc, actor)
            if len(before) + 1 + len(after) >= _WIN_LENGTH:
                return (*reversed(before), row * self._size + col, *after)
        return ()

    def _matching_stones(self, row: int, col: int, dr: int, dc: int, actor: int) -> list[int]:
        stones = []
        row, col = row + dr, col + dc
        while 0 <= row < self._size and 0 <= col < self._size and self._board[row, col] == actor:
            stones.append(row * self._size + col)
            row, col = row + dr, col + dc
        return stones

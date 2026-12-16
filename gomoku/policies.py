"""Seedable baseline policies for play, evaluation, and self-play."""

from collections.abc import Sequence

import numpy as np

from .batch import BatchObservation
from .engine import _DIRECTIONS, _WIN_LENGTH

_LINE_WEIGHTS = np.array([0, 2, 12, 80, 250], dtype=np.int32)


def random_policy(batch: BatchObservation, rngs: Sequence[np.random.Generator]) -> np.ndarray:
    """Sample a uniformly random legal action for each board in the batch."""
    actions = np.empty(len(batch.action_mask), dtype=np.int64)
    for row, (mask, rng) in enumerate(zip(batch.action_mask, rngs, strict=True)):
        actions[row] = rng.choice(_legal_actions(mask))
    return actions


def heuristic_policy(batch: BatchObservation, rngs: Sequence[np.random.Generator]) -> np.ndarray:
    """Win, block immediate wins, or favor moves that form open lines."""
    actions = np.empty(len(batch.action_mask), dtype=np.int64)
    size = batch.board.shape[-1]
    center_distance = np.abs(np.arange(size) - (size - 1) / 2)
    center_preference = (center_distance[:, None] + center_distance[None, :]) / size
    positions = zip(batch.board, batch.action_mask, rngs, strict=True)
    for row, (board, mask, rng) in enumerate(positions):
        legal = _legal_actions(mask)
        own, opponent = board.astype(np.bool_)
        vacant = ~(own | opponent)
        own_score, own_win = _line_scores(own, vacant)
        opponent_score, opponent_win = _line_scores(opponent, vacant)

        winning = legal[own_win.ravel()[legal]]
        blocking = legal[opponent_win.ravel()[legal]]
        if winning.size:
            legal = winning
        elif blocking.size:
            legal = blocking

        scores = (9 * own_score + 8 * opponent_score - center_preference).ravel()[legal]
        actions[row] = rng.choice(legal[scores == scores.max()])
    return actions


def _legal_actions(mask: np.ndarray) -> np.ndarray:
    actions = np.flatnonzero(mask)
    if not actions.size:
        raise ValueError("the policy requires at least one legal action per environment")
    return actions


def _line_scores(stones: np.ndarray, vacant: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radius = _WIN_LENGTH - 1
    padded_stones = np.pad(stones, radius)
    padded_vacant = np.pad(vacant, radius)
    score = np.zeros(stones.shape, dtype=np.int32)
    wins = np.zeros(stones.shape, dtype=np.bool_)
    size = stones.shape[0]
    for dr, dc in _DIRECTIONS:
        count = np.zeros(stones.shape, dtype=np.int8)
        open_ends = np.zeros(stones.shape, dtype=np.int8)
        for direction in (-1, 1):
            contiguous = np.ones(stones.shape, dtype=np.bool_)
            for distance in range(1, radius + 1):
                r = radius + dr * direction * distance
                c = radius + dc * direction * distance
                neighborhood = np.s_[r:r + size, c:c + size]
                open_ends += contiguous & padded_vacant[neighborhood]
                contiguous &= padded_stones[neighborhood]
                count += contiguous
        wins |= count >= radius
        score += _LINE_WEIGHTS[np.minimum(count, radius)] * (1 + open_ends)
    return score, wins


POLICIES = {"random": random_policy, "heuristic": heuristic_policy}

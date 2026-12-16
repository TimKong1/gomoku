"""Sample completed games using a shared, centrally evaluated policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .batch import BatchGomokuEnv, BatchObservation
from .dataset import Episode, TrainingMove
from .engine import Observation

BatchPolicy = Callable[[BatchObservation, Sequence[np.random.Generator]], np.ndarray]


@dataclass
class _RunningEpisode:
    number: int
    rng: np.random.Generator
    moves: list[TrainingMove] = field(default_factory=list)


def collect_self_play(
    env: BatchGomokuEnv,
    policy: BatchPolicy,
    episodes: int,
    *,
    seed: int | None = None,
    policy_name: str = "custom",
) -> list[Episode]:
    """Collect exactly `episodes` games and return them in launch order."""
    if isinstance(episodes, (bool, np.bool_)) or not isinstance(episodes, (int, np.integer)):
        raise ValueError("episodes must be a nonnegative integer")
    if episodes < 0:
        raise ValueError("episodes must be a nonnegative integer")
    if episodes == 0:
        return []

    seeds = np.random.SeedSequence(seed).spawn(episodes)
    next_episode = min(env.num_envs, episodes)
    running = {
        slot: _RunningEpisode(slot, np.random.default_rng(seeds[slot]))
        for slot in range(next_episode)
    }
    completed: dict[int, Episode] = {}
    batch = env.reset(indices=running)

    while running:
        indices = list(running)
        actions = policy(batch, tuple(running[slot].rng for slot in indices))
        result = env.step(actions, indices=indices)
        restart = []

        for row, slot in enumerate(indices):
            current = running[slot]
            observation = Observation(batch.board[row], batch.action_mask[row], int(batch.to_play[row]))
            current.moves.append(TrainingMove(observation, int(actions[row]), "ai", policy_name))
            if not result.terminated[row]:
                continue

            completed[current.number] = Episode(
                f"selfplay-{current.number}", tuple(current.moves), result.winner[row]
            )
            if next_episode < episodes:
                running[slot] = _RunningEpisode(next_episode, np.random.default_rng(seeds[next_episode]))
                restart.append(slot)
                next_episode += 1
            else:
                del running[slot]

        if restart:
            env.reset(indices=restart)
        if running:
            if restart or len(running) != len(indices):
                batch = env.observe(indices=running)
            else:
                batch = result.observation

    return [completed[number] for number in range(episodes)]

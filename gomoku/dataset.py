"""Common training format for browser games and self-play."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

import numpy as np

from .engine import Observation


@dataclass(frozen=True)
class TrainingMove:
    observation: Observation
    action: int
    controller: str
    policy_name: str = ""


@dataclass(frozen=True)
class Episode:
    episode_id: str
    moves: Sequence[TrainingMove]
    winner: int | None


def dataset_arrays(episodes: Sequence[Episode], size: int) -> dict[str, np.ndarray]:
    offsets = np.zeros(len(episodes) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(episode.moves) for episode in episodes], dtype=np.int64)
    count = int(offsets[-1])
    observations = np.empty((count, 2, size, size), dtype=np.uint8)
    action_masks = np.empty((count, size * size), dtype=np.bool_)
    actions = np.empty(count, dtype=np.int64)
    actors = np.empty(count, dtype=np.int8)
    rewards = np.zeros(count, dtype=np.int8)
    terminated = np.zeros(count, dtype=np.bool_)
    outcome_valid = np.zeros(count, dtype=np.bool_)
    value_targets = np.zeros(count, dtype=np.int8)
    controllers = []
    policy_names = []

    for episode, start, end in zip(episodes, offsets[:-1], offsets[1:]):
        if start == end:
            raise ValueError(f"episode {episode.episode_id} contains no moves")
        for index, move in enumerate(episode.moves, start=int(start)):
            observations[index] = move.observation.board
            action_masks[index] = move.observation.action_mask
            actions[index] = move.action
            actors[index] = move.observation.to_play
            controllers.append(move.controller)
            policy_names.append(move.policy_name)

        if episode.winner is None:
            continue

        outcome_valid[start:end] = True
        terminated[end - 1] = True
        if episode.winner:
            value_targets[start:end] = episode.winner * actors[start:end]
            rewards[end - 1] = 1

    return {
        "observations": observations,
        "action_masks": action_masks,
        "actions": actions,
        "actors": actors,
        "controllers": np.asarray(controllers, dtype=np.str_),
        "policy_names": np.asarray(policy_names, dtype=np.str_),
        "rewards": rewards,
        "terminated": terminated,
        "value_targets": value_targets,
        "outcome_valid": outcome_valid,
        "episode_offsets": offsets,
        "episode_ids": np.asarray([episode.episode_id for episode in episodes], dtype=np.str_),
    }


def save_dataset(path: str | Path, episodes: Sequence[Episode], size: int) -> None:
    """Write a NumPy archive and replace the destination after a successful write."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = dataset_arrays(episodes, size)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as file:
            temporary = Path(file.name)
            np.savez_compressed(file, **arrays)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

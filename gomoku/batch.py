"""Batched Gomoku environments with optional persistent worker processes."""

import multiprocessing as mp
from collections.abc import Iterable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Literal, cast

import numpy as np

from .engine import GomokuEnv, Observation, StepResult, _integer

_Operation = Literal["reset", "observe", "step"]
_Request = tuple[int, int | None]


@dataclass(frozen=True)
class BatchObservation:
    board: np.ndarray
    action_mask: np.ndarray
    to_play: np.ndarray


@dataclass(frozen=True)
class BatchStepResult:
    observation: BatchObservation
    actor: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    winner: tuple[int | None, ...]


def _dispatch(
    environments: dict[int, GomokuEnv], operation: _Operation, requests: list[_Request]
) -> list[Observation] | list[StepResult]:
    if operation == "observe":
        return [environments[slot].observe() for slot, _ in requests]
    if operation == "reset":
        return [environments[slot].reset() for slot, _ in requests]
    return [environments[slot].step(cast(int, action)) for slot, action in requests]


def _run_worker(connection: Connection, slots: range, size: int) -> None:
    environments = {slot: GomokuEnv(size) for slot in slots}
    try:
        while True:
            operation, requests = connection.recv()
            try:
                result = _dispatch(environments, operation, requests)
            except Exception as error:
                connection.send((False, f"{type(error).__name__}: {error}"))
            else:
                connection.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class BatchGomokuEnv:
    """A batch of independent games that advance one move per selected slot.

    Results follow the order of ``indices``. By default all slots are selected.
    Terminal positions remain available until an explicit reset. With workers
    enabled, each process owns its games for the lifetime of the batch. Use
    the context manager or call ``close`` to release worker processes.
    """

    def __init__(self, num_envs: int, size: int = 15, workers: int = 0) -> None:
        self._num_envs = _integer(num_envs, "num_envs")
        if self._num_envs < 1:
            raise ValueError("num_envs must be positive")
        workers = _integer(workers, "workers")
        if workers < 0:
            raise ValueError("workers must be non-negative")
        self._workers = min(workers, self._num_envs)

        first_game = GomokuEnv(size)
        self._size = first_game.size
        self._legal = np.ones((self._num_envs, self._size**2), dtype=np.bool_)
        self._terminated = np.zeros(self._num_envs, dtype=np.bool_)
        self._processes: list[tuple[Connection, BaseProcess]] = []
        self._environments: dict[int, GomokuEnv] = {}
        self._closed = False
        if self.workers:
            self._start_workers()
        else:
            self._environments = {0: first_game}
            self._environments.update({slot: GomokuEnv(size) for slot in range(1, self.num_envs)})

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def size(self) -> int:
        return self._size

    @property
    def workers(self) -> int:
        return self._workers

    def __enter__(self) -> "BatchGomokuEnv":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _start_workers(self) -> None:
        context = mp.get_context("spawn")
        try:
            for worker in range(self.workers):
                parent, child = context.Pipe()
                slots = range(worker, self.num_envs, self.workers)
                process = context.Process(
                    target=_run_worker, args=(child, slots, self.size), daemon=True
                )
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._processes.append((parent, process))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for connection, _ in self._processes:
            connection.close()
        for _, process in self._processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
        self._processes.clear()
        self._environments.clear()

    def reset(self, indices: Iterable[int] | None = None) -> BatchObservation:
        slots = self._checked_slots(indices)
        observations = cast(list[Observation], self._call("reset", [(slot, None) for slot in slots]))
        for slot in slots:
            self._legal[slot] = True
            self._terminated[slot] = False
        return self._stack(observations)

    def observe(self, indices: Iterable[int] | None = None) -> BatchObservation:
        slots = self._checked_slots(indices)
        observations = cast(list[Observation], self._call("observe", [(slot, None) for slot in slots]))
        return self._stack(observations)

    def step(self, actions: Iterable[int], indices: Iterable[int] | None = None) -> BatchStepResult:
        slots = self._checked_slots(indices)
        try:
            moves = tuple(_integer(action, "action") for action in actions)
        except TypeError as error:
            raise ValueError("actions must be a one-dimensional iterable") from error
        if len(moves) != len(slots):
            raise ValueError("provide one action for each selected environment")

        requests = list(zip(slots, moves, strict=True))
        for slot, action in requests:
            if self._terminated[slot]:
                raise ValueError(f"environment {slot} has ended, reset before stepping again")
            if not 0 <= action < self.size**2:
                raise ValueError(f"action is outside the board in environment {slot}")
            if not self._legal[slot, action]:
                raise ValueError(f"cell is occupied in environment {slot}")

        results = cast(list[StepResult], self._call("step", requests))
        for slot, result in zip(slots, results, strict=True):
            self._legal[slot] = result.observation.action_mask
            self._terminated[slot] = result.terminated
        return BatchStepResult(
            observation=self._stack([result.observation for result in results]),
            actor=np.array([result.actor for result in results], dtype=np.int8),
            reward=np.array([result.reward for result in results], dtype=np.int8),
            terminated=np.array([result.terminated for result in results], dtype=np.bool_),
            winner=tuple(result.winner for result in results),
        )

    def _checked_slots(self, indices: Iterable[int] | None) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("the batch environment is closed")
        if indices is None:
            return tuple(range(self.num_envs))
        try:
            slots = tuple(_integer(slot, "environment index") for slot in indices)
        except TypeError as error:
            raise ValueError("indices must be a one-dimensional iterable") from error
        if any(slot < 0 or slot >= self.num_envs for slot in slots):
            raise ValueError("environment index is out of range")
        if len(set(slots)) != len(slots):
            raise ValueError("environment indices must be unique")
        return slots

    def _stack(self, observations: list[Observation]) -> BatchObservation:
        if not observations:
            return BatchObservation(
                np.empty((0, 2, self.size, self.size), dtype=np.uint8),
                np.empty((0, self.size**2), dtype=np.bool_),
                np.empty((0,), dtype=np.int8),
            )
        return BatchObservation(
            np.stack([observation.board for observation in observations]),
            np.stack([observation.action_mask for observation in observations]),
            np.array([observation.to_play for observation in observations], dtype=np.int8),
        )

    def _call(
        self, operation: _Operation, requests: list[_Request]
    ) -> list[Observation] | list[StepResult]:
        if not self.workers:
            return _dispatch(self._environments, operation, requests)

        by_worker: list[list[_Request]] = [[] for _ in self._processes]
        for slot, action in requests:
            by_worker[slot % self.workers].append((slot, action))
        pending = [
            (worker, self._processes[worker][0], group)
            for worker, group in enumerate(by_worker)
            if group
        ]
        results = {}
        try:
            for worker, connection, group in pending:
                connection.send((operation, group))
            for worker, connection, group in pending:
                succeeded, payload = connection.recv()
                if not succeeded:
                    raise RuntimeError(f"Gomoku worker {worker} failed: {payload}")
                for (slot, _), result in zip(group, payload, strict=True):
                    results[slot] = result
        except (EOFError, OSError) as error:
            self.close()
            raise RuntimeError(f"Gomoku worker {worker} disconnected") from error
        except BaseException:
            self.close()
            raise
        return [results[slot] for slot, _ in requests]

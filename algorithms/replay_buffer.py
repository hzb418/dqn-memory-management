"""Store DQN transitions and sample batches of past experience."""

from random import Random
from typing import NamedTuple

import numpy as np


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBatch(NamedTuple):
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, *, seed: int | None = None) -> None:
        """Allocate a buffer for one DQN input width."""
        if capacity < 1 or state_dim < 1:
            raise ValueError("capacity and state_dim must be positive")

        self._capacity = capacity
        self._state_dim = state_dim
        self._transitions: list[Transition] = []
        self._write_index = 0
        self._random = Random(seed)

    def __len__(self) -> int:
        return len(self._transitions)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition, replacing the oldest entry when full."""
        expected_shape = (self._state_dim,)
        if state.shape != expected_shape or next_state.shape != expected_shape:
            raise ValueError(f"state and next_state must both have shape {expected_shape}")
        if action not in (0, 1):
            raise ValueError("action must be 0 (SKIP) or 1 (KEEP)")

        transition = Transition(
            state.astype(np.float32, copy=True),
            int(action),
            float(reward),
            next_state.astype(np.float32, copy=True),
            bool(done),
        )
        if len(self) < self._capacity:
            self._transitions.append(transition)
        else:
            self._transitions[self._write_index] = transition
        self._write_index = (self._write_index + 1) % self._capacity

    def sample(self, batch_size: int) -> ReplayBatch:
        """Sample distinct entries uniformly and stack them by field."""
        if not 1 <= batch_size <= len(self):
            raise ValueError("batch_size must be between 1 and the number of stored transitions")

        transitions = self._random.sample(self._transitions, batch_size)
        states, actions, rewards, next_states, dones = zip(*transitions)
        return ReplayBatch(
            np.stack(states),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.stack(next_states),
            np.asarray(dones, dtype=np.bool_),
        )

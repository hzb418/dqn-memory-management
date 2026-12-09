"""Encode the candidate, memory contents, KEEP ages, and episode progress."""

from collections.abc import Sequence
from typing import TypedDict

import numpy as np


class Fact(TypedDict):
    key: str
    value: str
    category: str
    timestamp: int


# Rows define (category, allowed values) in the shared vocabulary order.
FACT_SCHEMA = {
    "language": ("skill", ("Python", "Java", "C++")),
    "research": ("research", ("RL", "NLP", "Vision")),
    "project": ("project", ("Agent Memory", "Search", "Robotics")),
    "framework": ("tool", ("PyTorch", "JAX", "TensorFlow")),
    "database": ("tool", ("SQLite", "Postgres", "Redis")),
    "editor": ("tool", ("VS Code", "Vim", "PyCharm")),
    "food": ("temporary", ("Pizza", "Noodles", "Rice")),
    "drink": ("temporary", ("Tea", "Coffee", "Water")),
    "sport": ("temporary", ("Running", "Swimming", "Cycling")),
    "music": ("temporary", ("Jazz", "Pop", "Classical")),
    "travel": ("temporary", ("Mountains", "Beach", "City")),
    "preference": ("preference", ("Practice", "Reading", "Discussion")),
}


class StateBuilder:
    """Preserve memory list positions and zero-pad unused slots."""

    def __init__(self, *, include_time_features: bool = True) -> None:
        self.include_time_features = include_time_features
        categories = dict.fromkeys(category for category, _ in FACT_SCHEMA.values())
        value_pairs = (
            (key, value)
            for key, (_, values) in FACT_SCHEMA.items()
            for value in values
        )
        self._key_indices = {key: i for i, key in enumerate(FACT_SCHEMA)}
        self._value_indices = {pair: i for i, pair in enumerate(value_pairs)}
        self._category_indices = {category: i for i, category in enumerate(categories)}
        self.fact_dim = (
            len(self._key_indices) + len(self._value_indices) + len(self._category_indices)
        )

    def state_dim(self, capacity: int) -> int:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        size = (1 + capacity) * self.fact_dim + 4
        if self.include_time_features:
            size += capacity + 1
        return size

    def _encode_fact(self, fact: Fact, target: np.ndarray) -> None:
        key = fact["key"]
        key_size = len(self._key_indices)
        value_size = len(self._value_indices)
        key_index = self._key_indices.get(key)
        if key_index is not None:
            target[key_index] = 1
        value_index = self._value_indices.get((key, fact["value"]))
        if value_index is not None:
            target[key_size + value_index] = 1
        category_index = self._category_indices.get(fact["category"])
        if category_index is not None:
            target[key_size + value_size + category_index] = 1

    def build(
        self,
        candidate: Fact,
        memory: Sequence[Fact],
        capacity: int,
        *,
        prior_count: int,
        step: int | None = None,
        episode_length: int | None = None,
    ) -> np.ndarray:
        """prior_count counts (key, value) in the raw stream before this step."""
        size = self.state_dim(capacity)
        if len(memory) > capacity:
            raise ValueError("memory length exceeds capacity")
        if prior_count < 0:
            raise ValueError("prior_count must be nonnegative")

        state = np.zeros(size, dtype=np.float32)
        self._encode_fact(candidate, state[:self.fact_dim])
        for slot, fact in enumerate(memory, start=1):
            start = slot * self.fact_dim
            self._encode_fact(fact, state[start:start + self.fact_dim])
        offset = (1 + capacity) * self.fact_dim
        state[offset:offset + 4] = (capacity, len(memory) / capacity, prior_count == 0, prior_count)
        if self.include_time_features:
            if type(episode_length) is not int or episode_length < 1:
                raise ValueError("episode_length must be a positive integer")
            if type(step) is not int or not 0 <= step < episode_length:
                raise ValueError("step must be in [0, episode_length) for a candidate")
            for slot, fact in enumerate(memory):
                age = candidate["timestamp"] - fact["timestamp"]
                if age < 0:
                    raise ValueError("memory KEEP timestamp exceeds candidate timestamp")
                state[offset + 4 + slot] = age / episode_length
            state[-1] = step / episode_length
        return state

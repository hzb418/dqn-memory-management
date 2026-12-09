"""Evaluate greedy DQN and reference baselines on matched episode seeds."""

from collections import Counter
from collections.abc import Callable, Iterable
import math
from pathlib import Path
from typing import Protocol

import torch

from algorithms.dqn import QNetwork
from experiments.train import MemoryEnvironment, Observation, observation_to_state
from memory.state_builder import FACT_SCHEMA, StateBuilder


Policy = Callable[[Observation], int]
CATEGORIES = tuple(dict.fromkeys(category for category, _ in FACT_SCHEMA.values()))


class EvaluationEnvironment(MemoryEnvironment, Protocol):
    def evaluate(self) -> dict:
        """Score final memory on held-out probes without changing environment state."""
        ...


def load_policy(checkpoint: str | Path) -> Policy:
    """Load a CPU DQN policy and verify the checkpoint's input encoding."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved_schema = saved.get("fact_schema")
    if not isinstance(saved_schema, dict) or list(saved_schema.items()) != list(FACT_SCHEMA.items()):
        raise ValueError("checkpoint vocabulary or its encoding order differs from FACT_SCHEMA")

    if saved.get("state_encoding") != {"version": 2, "include_time_features": True}:
        raise ValueError("unsupported checkpoint state encoding")
    builder = StateBuilder()
    capacity = saved["capacity"]
    expected_dim = builder.state_dim(capacity)
    if saved["state_dim"] != expected_dim:
        raise ValueError("checkpoint state_dim does not match its capacity and the current encoder")

    network = QNetwork(expected_dim)
    network.load_state_dict(saved["online_network"])
    network.eval()

    def select_action(obs: Observation) -> int:
        if obs["fact"] is None:
            raise ValueError("cannot select an action without a candidate fact")
        state = observation_to_state(obs, builder, capacity)
        return network.select_action(state, epsilon=0.0)

    return select_action


def evaluate(
    env: EvaluationEnvironment,
    policy: Policy,
    episode_seeds: Iterable[int],
    method: str,
    *,
    expected_capacity: int | None = None,
) -> list[dict]:
    """Return per-episode QA accuracy, admission rate, final usage, and composition."""
    rows = []
    for seed in episode_seeds:
        obs, _ = env.reset(seed=seed)
        capacity = obs["capacity"]
        if expected_capacity is not None and capacity != expected_capacity:
            raise ValueError("environment capacity differs from the requested experiment capacity")
        if capacity < 1:
            raise ValueError("environment capacity must be positive")
        done = obs["fact"] is None
        steps = 0
        keep_count = 0
        episode_reward = 0.0

        while not done:
            action = policy(obs)
            if action not in (0, 1):
                raise ValueError("policy must return 0 (SKIP) or 1 (KEEP)")
            obs, reward, done, _ = env.step(int(action))
            if obs["capacity"] != capacity:
                raise ValueError("environment capacity changed within an episode")
            if not done and obs["fact"] is None:
                raise ValueError("env.step returned done=False without a next candidate")
            steps += 1
            keep_count += int(action)
            episode_reward += float(reward)

        memory = obs["memory"]
        if len(memory) > capacity:
            raise ValueError("final memory exceeds the environment capacity")
        accuracy = float(env.evaluate()["qa_accuracy"])
        if not math.isfinite(accuracy) or not 0.0 <= accuracy <= 1.0:
            raise ValueError("evaluate must return a finite QA accuracy in [0, 1]")

        counts = Counter(fact["category"] for fact in memory)
        row = {
            "method": method,
            "episode_seed": seed,
            "qa_accuracy": accuracy,
            "keep_rate": keep_count / steps if steps else 0.0,
            "memory_usage": len(memory) / capacity,
            "steps": steps,
            "reward": episode_reward,
        }
        row.update({f"category_{category}_count": counts[category] for category in CATEGORIES})
        rows.append(row)
    return rows

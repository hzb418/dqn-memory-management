"""Train a memory DQN against the shared reset/step environment interface."""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Protocol, TypedDict

import numpy as np
import torch

from algorithms.dqn import DQNAgent
from algorithms.replay_buffer import ReplayBuffer
from memory.state_builder import FACT_SCHEMA, Fact, StateBuilder


class Observation(TypedDict):
    fact: Fact | None
    prior_count: int
    memory: list[Fact]
    capacity: int
    step: int
    episode_length: int


class MemoryEnvironment(Protocol):
    def reset(self, *, seed: int) -> tuple[Observation, dict]:
        """Start an episode with empty memory and the first candidate."""
        ...

    def step(self, action: int) -> tuple[Observation, float, bool, dict]:
        """Apply an action and return the next observation, reward, and done."""
        ...


@dataclass
class TrainConfig:
    episodes: int = 1000
    replay_capacity: int = 5000
    batch_size: int = 64
    learning_rate: float = 0.001
    gamma: float = 0.95
    target_update_interval: int = 10
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10000
    seed: int = 0
    auto_keep_until_full: bool = False
    update_every: int = 32

    def __post_init__(self) -> None:
        counts = (
            self.episodes, self.replay_capacity, self.batch_size,
            self.target_update_interval, self.epsilon_decay_steps, self.update_every,
        )
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("episode counts, capacities, batch size, and intervals must be positive integers")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size must not exceed replay_capacity")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        if not 0 <= self.gamma <= 1 or not self.learning_rate > 0:
            raise ValueError("gamma must be in [0, 1] and learning_rate must be positive")

    def epsilon_at(self, total_steps: int) -> float:
        """Linearly decay exploration according to completed environment actions."""
        progress = min(total_steps / self.epsilon_decay_steps, 1.0)
        return self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)


def observation_to_state(
    obs: Observation, builder: StateBuilder, capacity: int,
) -> np.ndarray:
    """Encode an observation, or return zeros for an empty/terminal observation."""
    if obs["capacity"] != capacity:
        raise ValueError("capacity changed within this training run; initialize a new run for the new capacity")
    if obs["fact"] is None:
        return np.zeros(builder.state_dim(capacity), dtype=np.float32)
    return builder.build(
        obs["fact"], obs["memory"], capacity, prior_count=obs["prior_count"],
        step=obs.get("step"), episode_length=obs.get("episode_length"),
    )


def train(
    env: MemoryEnvironment,
    config: TrainConfig,
    *,
    output_dir: str | Path = "results/train",
    expected_capacity: int | None = None,
) -> tuple[DQNAgent, list[dict]]:
    """Train on CPU, save model.pt and training.csv, and return agent and metrics."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    builder = StateBuilder()
    obs, _ = env.reset(seed=config.seed)
    capacity = obs["capacity"]
    if expected_capacity is not None and capacity != expected_capacity:
        raise ValueError("environment capacity differs from the requested experiment capacity")
    state_dim = builder.state_dim(capacity)
    agent = DQNAgent(
        state_dim,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        target_update_interval=config.target_update_interval,
        forced_keep_usage_index=(
            (1 + capacity) * builder.fact_dim + 1
            if config.auto_keep_until_full else None
        ),
    )
    replay = ReplayBuffer(config.replay_capacity, state_dim, seed=config.seed)
    total_steps = 0
    metrics = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    columns = ["episode", "steps", "reward", "mean_loss", "updates", "epsilon", "total_steps"]

    with (output_path / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for episode in range(config.episodes):
            if episode > 0:
                obs, _ = env.reset(seed=config.seed + episode)
            state = observation_to_state(obs, builder, capacity)
            done = obs["fact"] is None
            episode_reward = 0.0
            episode_steps = 0
            losses = []
            epsilon = config.epsilon_at(total_steps)

            while not done:
                epsilon = config.epsilon_at(total_steps)
                # Preserve the original exploration RNG draws, but record and
                # execute the same action when the experiment forces KEEP.
                requested_action = agent.online_network.select_action(state, epsilon)
                action = (1 if config.auto_keep_until_full and len(obs["memory"]) < capacity
                          else requested_action)
                next_obs, reward, done, _ = env.step(action)
                next_state = store_transition(replay, builder, capacity, state, action, next_obs, reward, done)

                total_steps += 1
                if len(replay) >= config.batch_size and total_steps % config.update_every == 0:
                    losses.append(agent.train_step(replay.sample(config.batch_size)))

                episode_reward += float(reward)
                episode_steps += 1
                state = next_state
                obs = next_obs

            row = dict(
                episode=episode + 1,
                steps=episode_steps,
                reward=episode_reward,
                mean_loss=float(np.mean(losses)) if losses else None,
                updates=agent.update_count,
                epsilon=epsilon,
                total_steps=total_steps,
            )
            metrics.append(row)
            writer.writerow(row)
            handle.flush()

    checkpoint = {
        "online_network": agent.online_network.state_dict(),
        "target_network": agent.target_network.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "update_count": agent.update_count,
        "total_steps": total_steps,
        "state_dim": state_dim,
        "capacity": capacity,
        "fact_schema": FACT_SCHEMA,
        "state_encoding": {"version": 2, "include_time_features": True},
        "config": asdict(config),
    }
    temporary_path = output_path / "model.pt.tmp"
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(output_path / "model.pt")
    return agent, metrics


def store_transition(
    replay: ReplayBuffer,
    builder: StateBuilder,
    capacity: int,
    state: np.ndarray,
    action: int,
    next_obs: Observation,
    reward: float,
    done: bool,
) -> np.ndarray:
    if not done and next_obs["fact"] is None:
        raise ValueError("env.step returned done=False without a next candidate")
    next_state = observation_to_state(next_obs, builder, capacity)
    if done:
        next_state = np.zeros_like(next_state)
    replay.add(state, action, reward, next_state, done)
    return next_state

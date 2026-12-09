"""Q-network and DQN updates for the memory agent."""

from copy import deepcopy
import random

import numpy as np
import torch
from torch import Tensor, nn

from .replay_buffer import ReplayBatch


class QNetwork(nn.Module):
    """Estimate Q-values in action order: SKIP (0), KEEP (1)."""

    def __init__(self, state_dim: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.layers = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, state: Tensor) -> Tensor:
        """Map a state of shape (D,) or a batch of shape (N, D) to Q-values."""
        return self.layers(state)

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        """Choose SKIP (0) or KEEP (1) with epsilon-greedy exploration."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if state.shape != (self.state_dim,):
            raise ValueError(f"state must have shape ({self.state_dim},)")

        if epsilon > 0.0 and random.random() < epsilon:
            return random.randrange(2)

        parameter = next(self.parameters())
        state_tensor = torch.as_tensor(state, dtype=parameter.dtype, device=parameter.device)
        with torch.no_grad():
            return int(self(state_tensor).argmax().item())


class DQNAgent:
    """Train an online Q-network using a separate target network."""

    def __init__(
        self,
        state_dim: int,
        *,
        learning_rate: float = 0.001,
        gamma: float = 0.95,
        target_update_interval: int = 10,
        forced_keep_usage_index: int | None = None,
    ) -> None:
        """Count target synchronization intervals in optimizer updates."""
        if type(target_update_interval) is not int or target_update_interval < 1:
            raise ValueError("target_update_interval must be a positive integer")

        self.online_network = QNetwork(state_dim)
        self.target_network = deepcopy(self.online_network)
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.target_update_interval = target_update_interval
        self.update_count = 0
        # StateBuilder stores memory usage at this index; no encoder changes.
        if forced_keep_usage_index is not None and not 0 <= forced_keep_usage_index < state_dim:
            raise ValueError("forced_keep_usage_index must be within state_dim")
        self.forced_keep_usage_index = forced_keep_usage_index

    def sync_target_network(self) -> None:
        """Copy the current online weights into the target network."""
        self.target_network.load_state_dict(self.online_network.state_dict())

    def train_step(self, batch: ReplayBatch) -> float:
        """Update the online network once and return the batch mean squared error."""
        states = torch.from_numpy(batch.states)
        actions = torch.from_numpy(batch.actions)
        rewards = torch.from_numpy(batch.rewards)
        next_states = torch.from_numpy(batch.next_states)
        dones = torch.from_numpy(batch.dones)

        predicted_q = self.online_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = self.target_network(next_states)
            next_q = next_values.max(dim=1).values
            if self.forced_keep_usage_index is not None:
                underfull = next_states[:, self.forced_keep_usage_index] < 1.0
                next_q = torch.where(underfull, next_values[:, 1], next_q)
            target_q = rewards + self.gamma * next_q.masked_fill(dones, 0.0)

        loss = nn.functional.mse_loss(predicted_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.update_count += 1
        if self.update_count % self.target_update_interval == 0:
            self.sync_target_network()
        return loss.item()

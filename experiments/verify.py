"""Verify exact scoring and run a small training and evaluation example."""

import random
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from environment import EnvironmentConfig, KEEP, MemoryEnvironment
from experiments.evaluate import evaluate, load_policy
from experiments.train import train
from run import TRAINING, enforce_keep


def reference_score(memory, queries):
    correct = 0
    for query in queries:
        matches = [fact for fact in memory if fact["key"] == query["key"]]
        latest = max(matches, key=lambda fact: fact["timestamp"], default=None)
        answer = "UNKNOWN" if latest is None else latest["value"]
        correct += answer == query["answer"]
    return correct / len(queries)


def verify_scoring():
    rng = random.Random(20261209)
    for capacity in (3, 5, 8):
        env = MemoryEnvironment(EnvironmentConfig(capacity=capacity))
        for seed in range(100):
            obs, _ = env.reset(seed=seed)
            total_reward = 0.0
            for step in range(25):
                before = reference_score(obs["memory"], env._probes)
                action = KEEP if len(obs["memory"]) < capacity else rng.randrange(2)
                next_obs, reward, done, _ = env.step(action)
                after = reference_score(next_obs["memory"], env._probes)
                assert reward == after - before, (capacity, seed, step)
                assert done == (step == 24)
                total_reward += reward
                obs = next_obs
            assert total_reward == reference_score(obs["memory"], env._probes)
            assert env.evaluate()["qa_accuracy"] == reference_score(obs["memory"], env._test_queries)
    print("Exact agreement in 7,500 step rewards and 300 terminal scores.")


def smoke_train():
    torch.set_num_threads(1)
    config = EnvironmentConfig(capacity=3)
    with TemporaryDirectory() as directory:
        agent, logs = train(MemoryEnvironment(config), replace(TRAINING, episodes=4),
                            output_dir=directory, expected_capacity=3)
        assert logs[-1]["total_steps"] == 100 and agent.update_count == 2
        policy = enforce_keep(load_policy(Path(directory) / "model.pt"))
        rows = evaluate(MemoryEnvironment(config), policy, range(6500000, 6500004),
                        "DQN", expected_capacity=3)
        assert len(rows) == 4 and all(row["steps"] == 25 for row in rows)
    print("Smoke example passed: 4 training episodes, 2 updates, 4 test episodes.")


if __name__ == "__main__":
    verify_scoring()
    smoke_train()

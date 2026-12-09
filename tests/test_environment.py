"""Causal observations, data validity, episode boundaries, and fair replay."""
import copy
import random
import unittest
from unittest.mock import patch

import numpy as np

from environment import MemoryEnvironment, EnvironmentConfig
from environment.user_generator import generate_user, SCHEMA, PROFILE_BY_TYPE
from environment.fact_generator import generate_facts
from experiments.train import observation_to_state
from memory.state_builder import StateBuilder


class EnvironmentTests(unittest.TestCase):
    def test_fact_stream(self):
        user = generate_user(random.Random(42))
        before = copy.deepcopy(user)
        core = PROFILE_BY_TYPE[user['user_type']]
        stream, final = generate_facts(user['profile'], core, 25, .35, random.Random(43))
        self.assertEqual(user, before)
        self.assertEqual(len(stream), 25)
        self.assertEqual({f['key'] for f in stream}, set(SCHEMA))
        self.assertEqual([f['timestamp'] for f in stream], list(range(1, 26)))
        latest = {}
        for f in stream:
            self.assertEqual(f['category'], SCHEMA[f['key']][0])
            self.assertIn(f['value'], SCHEMA[f['key']][1])
            if f['key'] in core:
                self.assertEqual(f['value'], user['profile'][f['key']])
            latest[f['key']] = f['value']
        self.assertEqual(final, latest)
        self.assertEqual((stream, final), generate_facts(user['profile'], core, 25, .35, random.Random(43)))

    def test_prior_count(self):
        user = generate_user(random.Random(42))
        events = [('language', 'Python'), ('language', 'Java'),
                  ('language', 'Python'), ('language', 'Python'), ('language', 'Java')]
        facts = [dict(key=k, value=v, category=SCHEMA[k][0], timestamp=i+1)
                 for i, (k, v) in enumerate(events)]
        final = dict(user['profile'], language='Java')
        env = MemoryEnvironment(EnvironmentConfig(capacity=1))
        with patch('environment.memory_environment.generate_user', return_value=user), \
                patch('environment.memory_environment.generate_facts', return_value=(facts, final)):
            obs, _ = env.reset(seed=42)
        expected = [0, 0, 1, 2, 1]
        for i, action in enumerate((0, 1, 1, 0, 1)):
            self.assertEqual(obs['prior_count'], expected[i])
            self.assertEqual(obs['fact']['timestamp'], i + 1)
            obs, _, done, _ = env.step(action)
        self.assertTrue(done)
        self.assertIsNone(obs['fact'])
        self.assertEqual(obs['prior_count'], 0)
        obs, _ = env.reset(seed=42)
        self.assertEqual(obs['prior_count'], 0)
        self.assertEqual(obs['memory'], [])

    def test_episode_bounds(self):
        env = MemoryEnvironment(EnvironmentConfig(capacity=3))
        with self.assertRaises(RuntimeError):
            env.step(1)
        obs, info = env.reset(seed=42)
        self.assertEqual(info, {})
        with self.assertRaises(RuntimeError):
            env.evaluate()
        for i in range(25):
            self.assertEqual(obs['step'], i)
            self.assertEqual(obs['fact']['timestamp'], i + 1)
            obs, _, done, _ = env.step(1)
            self.assertEqual(done, i == 24)
            self.assertLessEqual(len(obs['memory']), 3)
        self.assertEqual(obs['step'], 25)
        self.assertIsNone(obs['fact'])
        np.testing.assert_array_equal(observation_to_state(obs, StateBuilder(), 3), np.zeros(224))
        with self.assertRaises(RuntimeError):
            env.step(1)
        self.assertTrue(0 <= env.evaluate()['qa_accuracy'] <= 1)

    def test_seed_replay(self):
        left, right = MemoryEnvironment(), MemoryEnvironment()
        a, _ = left.reset(seed=2026)
        b, _ = right.reset(seed=2026)
        for _ in range(25):
            self.assertEqual(a['fact'], b['fact'])
            self.assertEqual(a['prior_count'], b['prior_count'])
            random.random()
            a, _, _, _ = left.step(0)
            b, _, _, _ = right.step(1)
        self.assertEqual(left._probes, right._probes)
        self.assertEqual(left._test_queries, right._test_queries)
        self.assertEqual(left._facts, right._facts)

    def test_observation_copy(self):
        env = MemoryEnvironment()
        obs, _ = env.reset(seed=42)
        self.assertEqual(set(obs), {'fact', 'prior_count', 'memory', 'capacity', 'step', 'episode_length'})
        original = copy.deepcopy(obs['fact'])
        obs['fact']['value'] = 'tampered'
        obs['prior_count'] = 999
        after, _, _, info = env.step(1)
        self.assertEqual(after['memory'], [original])
        self.assertEqual(info, {})

    def test_reward_sum(self):
        for action in (0, 1):
            env = MemoryEnvironment()
            env.reset(seed=42)
            total = 0
            for _ in range(25):
                _, reward, _, _ = env.step(action)
                total += reward
                if action == 0:
                    self.assertEqual(reward, 0)
            self.assertAlmostEqual(total, env._evaluator.utility(env._memory, env._probes))

    def test_state_encoding(self):
        builder = StateBuilder()
        for capacity, expected_dim in ((3, 224), (5, 334), (8, 499)):
            env = MemoryEnvironment(EnvironmentConfig(capacity=capacity))
            obs, _ = env.reset(seed=42)
            vector = observation_to_state(obs, builder, capacity)
            self.assertEqual(vector.shape, (expected_dim,))
            self.assertTrue(np.isfinite(vector).all())
            self.assertEqual(float(vector[:builder.fact_dim].sum()), 3)
            offset = (1 + capacity) * builder.fact_dim
            np.testing.assert_array_equal(vector[offset:offset+4], [capacity, 0, 1, 0])

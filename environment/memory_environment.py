"""Four-value step interface for student B; intentionally not a Gym Env."""
from copy import deepcopy
from dataclasses import dataclass
import random
from .user_generator import PROFILE_BY_TYPE, generate_user
from .fact_generator import generate_facts
from .query_generator import QUERY_WEIGHT, generate_queries
from memory.memory_bank import MemoryBank
from memory.reward_evaluator import RewardEvaluator

@dataclass(frozen=True)
class EnvironmentConfig:
    capacity: int = 5
    fact_count: int = 25
    probe_count: int = 64
    test_query_count: int = 256
    value_change_probability: float = 0.35

    def __post_init__(self):
        for value in (self.capacity, self.fact_count, self.probe_count, self.test_query_count):
            if type(value) is not int or value < 1:
                raise ValueError('all config counts must be positive integers')
        if not isinstance(self.value_change_probability, (int, float)) or not 0 <= self.value_change_probability <= 1:
            raise ValueError('value_change_probability must be in [0, 1]')

class MemoryEnvironment:
    def __init__(self, config=None):
        self.config = config or EnvironmentConfig()
        self._memory = MemoryBank(self.config.capacity)
        self._evaluator = RewardEvaluator()
        self._rng = random.Random()
        self._active = False

    def reset(self, seed=None):
        if seed is not None:
            if type(seed) is not int or seed < 0:
                raise ValueError('seed must be a nonnegative integer')
            self._rng.seed(seed)
        # Independent streams: policy randomness cannot affect the data.
        streams = [random.Random(self._rng.getrandbits(128)) for _ in range(4)]
        user = generate_user(streams[0])
        self.user_type = user["user_type"]
        core = PROFILE_BY_TYPE[self.user_type]
        self._facts, final = generate_facts(
            user["profile"], core, self.config.fact_count,
            self.config.value_change_probability, streams[1],
        )
        weights = {key: QUERY_WEIGHT if key in core else 1 for key in final}
        truth = dict(profile=final, query_weights=weights)
        self._probes = generate_queries(truth, self.config.probe_count, streams[2])
        self._test_queries = generate_queries(truth, self.config.test_query_count, streams[3])
        self._memory.clear()
        self._step = 0
        self._pair_counts = {}
        self._active = True
        return self._observation(), {}

    def _observation(self):
        fact = self._facts[self._step] if self._active else None
        prior_count = (self._pair_counts.get((fact['key'], fact['value']), 0)
                       if fact is not None else 0)
        return deepcopy(dict(fact=fact, prior_count=prior_count,
                             memory=self._memory.snapshot(), capacity=self.config.capacity,
                             step=self._step, episode_length=len(self._facts)))

    def step(self, action):
        if not self._active:
            raise RuntimeError('call reset before stepping or after termination')
        before = self._memory.snapshot()
        self._memory.apply(action, self._facts[self._step])
        reward = self._evaluator.calculate(before, self._memory.snapshot(), self._probes)
        fact = self._facts[self._step]
        pair = (fact['key'], fact['value'])
        self._pair_counts[pair] = self._pair_counts.get(pair, 0) + 1
        self._step += 1
        self._active = self._step < len(self._facts)
        return self._observation(), reward, not self._active, {}

    def evaluate(self):
        """Terminal-only held-out metric; call outside the policy decision loop."""
        if not hasattr(self, '_step') or self._active:
            raise RuntimeError('evaluation is available only after episode termination')
        return {'qa_accuracy': self._evaluator.utility(self._memory, self._test_queries),
                'memory_size': len(self._memory)}

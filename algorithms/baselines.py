"""Policies consume observations only, never an environment or hidden user."""
import random

class AlwaysKeep:
    def __call__(self, observation):
        return 1

class Random:
    def __init__(self, seed=0, keep_probability=0.5):
        if not 0 <= keep_probability <= 1:
            raise ValueError('keep_probability must be in [0, 1]')
        self.rng = random.Random(seed)
        self.probability = keep_probability

    def __call__(self, observation):
        return int(self.rng.random() < self.probability)

class RuleBased:
    """Fixed technical preference, selected before test, not tuned on test answers."""
    def __init__(self, categories=('skill', 'research', 'project', 'tool')):
        self.categories = frozenset(categories)

    def __call__(self, observation):
        fact = observation['fact']
        return int(fact is not None and fact['category'] in self.categories)

def make_policy(method, *, seed=0):
    """Create a public-observation policy for B's evaluation runner."""
    factories = {"AlwaysKeep": AlwaysKeep, "Rule-based": RuleBased}
    if method == "Random":
        return Random(seed=seed)
    if method not in factories:
        raise ValueError("unknown baseline method")
    return factories[method]()

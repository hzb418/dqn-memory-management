"""Hand-checkable examples for the current refresh-and-evict memory rules."""
import unittest

from memory.memory_bank import MemoryBank
from memory.reward_evaluator import RewardEvaluator


def fact(key, value, timestamp):
    return dict(key=key, value=value, category='skill', timestamp=timestamp)


class MemoryTests(unittest.TestCase):
    def test_eviction(self):
        bank = MemoryBank(2)
        bank.keep(fact('a', 'A', 1))
        bank.keep(fact('b', 'B', 2))
        evicted = bank.keep(fact('c', 'C', 3))
        self.assertEqual(evicted, fact('a', 'A', 1))
        self.assertEqual(bank.snapshot(), [fact('b', 'B', 2), fact('c', 'C', 3)])

    def test_duplicate_refresh(self):
        bank = MemoryBank(2)
        bank.keep(fact('a', 'A', 1))
        bank.keep(fact('b', 'B', 2))
        self.assertIsNone(bank.keep(fact('a', 'A', 3)))
        self.assertEqual(bank.snapshot(), [fact('a', 'A', 3), fact('b', 'B', 2)])
        self.assertEqual(bank.keep(fact('c', 'C', 4)), fact('b', 'B', 2))
        self.assertEqual(bank.snapshot(), [fact('a', 'A', 3), fact('c', 'C', 4)])

    def test_skip(self):
        bank = MemoryBank(1)
        bank.keep(fact('a', 'A', 1))
        before = bank.snapshot()
        bank.apply(0, fact('b', 'B', 2))
        self.assertEqual(bank.snapshot(), before)
        self.assertEqual(RewardEvaluator().calculate(before, bank.snapshot(),
                                                   [dict(key='a', answer='A')]), 0)

    def test_value_versions(self):
        bank = MemoryBank(2)
        bank.keep(fact('language', 'Python', 1))
        bank.keep(fact('language', 'Java', 3))
        bank.keep(fact('language', 'Java', 2))
        self.assertEqual(bank.snapshot(), [fact('language', 'Python', 1),
                                           fact('language', 'Java', 3)])

    def test_copy_isolation(self):
        bank = MemoryBank(1)
        source = fact('a', 'A', 1)
        bank.keep(source)
        source['value'] = 'changed'
        snapshot = bank.snapshot()
        snapshot[0]['value'] = 'changed again'
        self.assertEqual(bank.snapshot(), [fact('a', 'A', 1)])
        bank.clear()
        self.assertEqual(len(bank), 0)

    def test_invalid_input(self):
        bank = MemoryBank(1)
        bank.keep(fact('a', 'A', 1))
        for action in (-1, 2, True, 1.0, 'KEEP'):
            with self.assertRaises(ValueError):
                bank.apply(action, fact('b', 'B', 2))
            self.assertEqual(bank.snapshot(), [fact('a', 'A', 1)])
        with self.assertRaises(ValueError):
            bank.keep(dict(key='b', value='B', category='skill', timestamp=0))
        self.assertEqual(len(bank), 1)


class RewardTests(unittest.TestCase):
    def test_reward_values(self):
        evaluator = RewardEvaluator()
        queries = [dict(key='language', answer='Python')] * 3 + [dict(key='food', answer='Pizza')]
        language = [fact('language', 'Python', 1)]
        food = [fact('food', 'Pizza', 2)]
        self.assertEqual(evaluator.utility(language, queries), .75)
        self.assertEqual(evaluator.utility(food, queries), .25)
        self.assertEqual(evaluator.calculate(language, food, iter(queries)), -.5)
        self.assertEqual(evaluator.calculate([], language, queries), .75)
        self.assertEqual(evaluator.calculate(language, language, queries), 0)

    def test_latest_answer(self):
        evaluator = RewardEvaluator()
        memory = [fact('language', 'Java', 5), fact('language', 'Python', 1)]
        self.assertEqual(evaluator.utility(memory, [dict(key='language', answer='Java')]), 1)
        self.assertEqual(evaluator.utility(memory, [dict(key='language', answer='Python')]), 0)

    def test_missing_answer(self):
        evaluator = RewardEvaluator()
        self.assertEqual(evaluator.utility([], [dict(key='language', answer='secret')]), 0)
        with self.assertRaises(ValueError):
            evaluator.utility([], [])

    def test_refresh_reward(self):
        bank = MemoryBank(2)
        bank.keep(fact('language', 'Python', 1))
        bank.keep(fact('language', 'Java', 2))
        before = bank.snapshot()
        bank.keep(fact('language', 'Python', 3))
        self.assertEqual(RewardEvaluator().calculate(before, bank.snapshot(),
                                                   [dict(key='language', answer='Python')]), 1)

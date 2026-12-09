"""Pair-deduplicated memory; refresh KEEP timestamps and evict the minimum."""
from copy import deepcopy
from numbers import Integral

SKIP, KEEP = 0, 1

def validate_fact(fact):
    if not isinstance(fact, dict):
        raise ValueError('fact must be a dictionary')
    if any(not isinstance(fact.get(k), str) or fact[k] == ""
           for k in ('key', 'value', 'category')):
        raise ValueError('key/value/category must be nonempty strings')
    if type(fact.get('timestamp')) is not int or fact['timestamp'] < 1:
        raise ValueError('timestamp must be a positive integer')

class MemoryBank:
    def __init__(self, capacity=5):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('capacity must be a positive integer')
        self.capacity = capacity
        self._facts = []

    def snapshot(self):
        return deepcopy(self._facts)

    def clear(self):
        self._facts.clear()

    def __len__(self):
        return len(self._facts)

    def keep(self, fact):
        validate_fact(fact)
        for old in self._facts:
            if (old['key'], old['value']) == (fact['key'], fact['value']):
                # No extra slot or eviction. An older external event cannot
                # move the most recent successful KEEP time backwards.
                old['timestamp'] = max(old['timestamp'], fact['timestamp'])
                return None
        evicted = None
        if len(self) == self.capacity:
            oldest_index = min(range(len(self._facts)),
                               key=lambda index: self._facts[index]['timestamp'])
            evicted = self._facts.pop(oldest_index)
        self._facts.append(deepcopy(fact))
        return deepcopy(evicted)

    def apply(self, action, fact):
        if isinstance(action, bool) or not isinstance(action, Integral) or action not in (SKIP, KEEP):
            raise ValueError('action must be integer 0 (SKIP) or 1 (KEEP)')
        return self.keep(fact) if action == KEEP else None

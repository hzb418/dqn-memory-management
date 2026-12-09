"""Exact-match utility and its change after applying a memory action."""

from collections import Counter


class RewardEvaluator:
    """Index the most recent saved fact once per key, with the same exact scoring."""

    def utility(self, memory, queries):
        if not queries:
            raise ValueError("at least one query is required")
        facts = memory.snapshot() if hasattr(memory, "snapshot") else memory
        latest = {}
        for fact in facts:
            previous = latest.get(fact["key"])
            if previous is None or fact["timestamp"] > previous["timestamp"]:
                latest[fact["key"]] = fact
        answers = {key: fact["value"] for key, fact in latest.items()}
        counts = Counter((q["key"], q["answer"]) for q in queries)
        return sum(count for (key, value), count in counts.items()
                   if answers.get(key, "UNKNOWN") == value) / len(queries)


    def calculate(self, before, after, queries):
        paired = tuple(queries)
        return self.utility(after, paired) - self.utility(before, paired)

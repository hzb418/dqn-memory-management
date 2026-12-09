"""Sample and order the Fact stream for the 75/25 QA experiment."""

from .user_generator import SCHEMA


FACT_WEIGHT = 9
PROFILE_TIME_EXPONENT = 1.7
PROFILE_CHANGE_PROBABILITY = 0.0


def generate_facts(profile, core, count, change_probability, rng):
    """Return ordered Facts and the latest value of every Key in the full stream."""
    keys = list(profile)
    if count < len(keys):
        raise ValueError("fact count must allow at least one occurrence of each key")
    weights = [FACT_WEIGHT if key in core else 1 for key in keys]
    order = keys + rng.choices(keys, weights=weights, k=count - len(keys))
    order.sort(key=lambda key: rng.random() ** (
        PROFILE_TIME_EXPONENT if key in core else 1
    ))

    current = dict(profile)
    seen = {key: set() for key in keys}
    stream = []
    for step, key in enumerate(order, start=1):
        category, values = SCHEMA[key]
        update_probability = PROFILE_CHANGE_PROBABILITY if key in core else change_probability
        if seen[key] and rng.random() < update_probability:
            alternatives = [value for value in values if value != current[key]]
            weights = [3 if value in seen[key] else 1 for value in alternatives]
            current[key] = rng.choices(alternatives, weights=weights, k=1)[0]
        seen[key].add(current[key])
        stream.append(dict(key=key, value=current[key], category=category, timestamp=step))
    return stream, current

"""Queries and reference answers must never be policy observations."""

QUERY_WEIGHT = 9


def generate_queries(user, count, rng):
    if type(count) is not int or count < 1:
        raise ValueError('count must be a positive integer')
    keys = list(user['profile'])
    return [dict(question=f'What is the user\'s {key}?', key=key,
                 answer=user['profile'][key])
            for key in rng.choices(keys, weights=[user['query_weights'][key] for key in keys], k=count)]

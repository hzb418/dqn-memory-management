"""Sample the user type and initial values for an episode."""

import random

SCHEMA = {
    'language': ('skill', ('Python', 'Java', 'C++')),
    'research': ('research', ('RL', 'NLP', 'Vision')),
    'project': ('project', ('Agent Memory', 'Search', 'Robotics')),
    'framework': ('tool', ('PyTorch', 'JAX', 'TensorFlow')),
    'database': ('tool', ('SQLite', 'Postgres', 'Redis')),
    'editor': ('tool', ('VS Code', 'Vim', 'PyCharm')),
    'food': ('temporary', ('Pizza', 'Noodles', 'Rice')),
    'drink': ('temporary', ('Tea', 'Coffee', 'Water')),
    'sport': ('temporary', ('Running', 'Swimming', 'Cycling')),
    'music': ('temporary', ('Jazz', 'Pop', 'Classical')),
    'travel': ('temporary', ('Mountains', 'Beach', 'City')),
    'preference': ('preference', ('Practice', 'Reading', 'Discussion')),
}
USER_TYPES = ('technical', 'lifestyle', 'mixed')

PROFILE_BY_TYPE = {
    "technical": ("language", "framework", "database"),
    "lifestyle": ("food", "drink", "sport"),
    "mixed": ("research", "project", "preference"),
}


def generate_user(rng: random.Random):
    user_type = rng.choice(USER_TYPES)
    return {
        "user_type": user_type,
        "profile": {key: rng.choice(values) for key, (_, values) in SCHEMA.items()},
    }

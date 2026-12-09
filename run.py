"""Train or reevaluate the 25-Fact benchmark with update interval 32 and target interval 10."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import shutil
from statistics import mean, stdev

import torch

from algorithms.baselines import make_policy
from environment import EnvironmentConfig, KEEP, MemoryEnvironment
from environment.fact_generator import FACT_WEIGHT, PROFILE_CHANGE_PROBABILITY, PROFILE_TIME_EXPONENT
from environment.query_generator import QUERY_WEIGHT
from environment.user_generator import PROFILE_BY_TYPE
from experiments.evaluate import evaluate, load_policy
from experiments.train import TrainConfig, train

ROOT = Path(__file__).resolve().parent
SCENARIO = "query_archive_75"
CAPACITIES = (3, 5, 8)
SEEDS = (131000, 133000, 135000, 137000, 139000)
METHODS = ("DQN", "Random", "AlwaysKeep", "Rule-based")
METRICS = ("qa_accuracy", "keep_rate", "memory_usage", "reward")
TEST_START = 6500000
TEST_COUNT = 400
TRAINING = TrainConfig(
    gamma=1.0, auto_keep_until_full=True, update_every=32, target_update_interval=10,
)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def enforce_keep(policy):
    def choose(obs):
        # Keep the policy RNG sequence consistent even while KEEP is forced.
        requested_action = policy(obs)
        return KEEP if len(obs["memory"]) < obs["capacity"] else requested_action

    return choose


def run_case(job):
    directory, capacity, seed, saved_models = job
    torch.set_num_threads(1)
    relative = Path(SCENARIO) / f"capacity_{capacity}" / f"seed_{seed}"
    output = directory / relative
    config = EnvironmentConfig(capacity=capacity)
    if saved_models is None:
        training = replace(TRAINING, seed=seed)
        train(MemoryEnvironment(config), training, output_dir=output, expected_capacity=capacity)
    else:
        output.mkdir(parents=True)
        shutil.copy2(saved_models / relative / "model.pt", output / "model.pt")

    evaluation_seeds = range(TEST_START, TEST_START + TEST_COUNT)
    rows, per_seed = [], []
    for method in METHODS:
        policy = load_policy(output / "model.pt") if method == "DQN" else make_policy(method, seed=seed)
        scores = evaluate(MemoryEnvironment(config), enforce_keep(policy),
                          evaluation_seeds, method, expected_capacity=capacity)
        fields = dict(scenario=SCENARIO, capacity=capacity, seed=seed)
        rows.extend(dict(**fields, **row) for row in scores)
        per_seed.append(dict(**fields, method=method,
                             **{metric: mean(row[metric] for row in scores) for metric in METRICS}))
    write_csv(output / "evaluation.csv", rows)
    print(f"capacity={capacity} seed={seed} DQN={per_seed[0]['qa_accuracy']:.4%}", flush=True)
    return per_seed


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        groups[row["capacity"]][row["seed"]][row["method"]] = row["qa_accuracy"]

    summary = []
    for capacity, per_seed in groups.items():
        scores = list(per_seed.values())
        averages = {method: mean(score[method] for score in scores) for method in METHODS}
        gap_random = averages["DQN"] - averages["Random"]
        gap_alwayskeep = averages["DQN"] - averages["AlwaysKeep"]
        paired_gaps = [score["DQN"] - max(score["Random"], score["AlwaysKeep"]) for score in scores]
        summary.append(dict(
            scenario=SCENARIO, capacity=capacity, fact_weight=FACT_WEIGHT, query_weight=QUERY_WEIGHT,
            profile_change_probability=PROFILE_CHANGE_PROBABILITY, profile_time_exponent=PROFILE_TIME_EXPONENT,
            **{f"{method}_qa_mean": score for method, score in averages.items()},
            dqn_qa_std=stdev(score["DQN"] for score in scores),
            gap_vs_random=gap_random, gap_vs_alwayskeep=gap_alwayskeep,
            gap_vs_stronger_mean_baseline=min(gap_random, gap_alwayskeep),
            matched_gap_std=stdev(paired_gaps),
            paired_wins=sum(delta > 0 for delta in paired_gaps),
            seeds=len(scores),
        ))
    return summary


def experiment_settings():
    return dict(
        scenario=SCENARIO, capacities=CAPACITIES, seeds=SEEDS, methods=METHODS,
        evaluation_start=TEST_START, evaluation_episodes=TEST_COUNT, training=asdict(TRAINING),
        data=dict(
            fact_count=25, probe_count=64, test_query_count=256,
            fact_weight=FACT_WEIGHT, query_weight=QUERY_WEIGHT,
            profile_change_probability=PROFILE_CHANGE_PROBABILITY, profile_time_exponent=PROFILE_TIME_EXPONENT,
            other_value_change_probability=0.35, profile_by_type=PROFILE_BY_TYPE,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--evaluate-models", type=Path, metavar="RESULTS")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must be a new directory")
    saved_models = args.evaluate_models.resolve() if args.evaluate_models else None
    settings = json.dumps(experiment_settings(), indent=2)
    if saved_models is not None:
        saved_settings = json.loads((saved_models / "settings.json").read_text())
        # The evaluation policy list does not affect the saved DQN weights.
        expected_settings = json.loads(settings)
        saved_settings.pop("methods", None)
        expected_settings.pop("methods")
        if saved_settings != expected_settings:
            parser.error("--evaluate-models requires results from the fixed 25-Fact benchmark")

    output.mkdir(parents=True)
    (output / "settings.json").write_text(settings + "\n")
    jobs = [
        (output, cap, seed, saved_models) for cap, seed in product(CAPACITIES, SEEDS)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_case, jobs):
            rows.extend(result)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "summary.csv", summarize(rows))


if __name__ == "__main__":
    main()

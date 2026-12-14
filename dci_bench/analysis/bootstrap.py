"""Shared, deterministic cluster multipliers for paired estimates and intent shares."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def multiplier_weights(n_groups: int, seed: int, replicates: int) -> np.ndarray:
    # Every comparison starts with the same sorted group order. Never mutate a
    # shared draw when normalizing the weights within tasks or tools.
    weights = np.random.default_rng(seed).exponential(size=(replicates, n_groups))
    weights.setflags(write=False)
    return weights


def paired_draws(values, task_ids, cluster_ids, *, seed: int, replicates: int) -> np.ndarray:
    """Use one draw per distinct group, including groups spanning several tasks."""
    groups = {key: i for i, key in enumerate(sorted(set(cluster_ids), key=repr))}
    tasks = {key: i for i, key in enumerate(sorted(set(task_ids)))}
    # Sum repeated observations (models, tiers or related queries) before
    # applying the multiplier. Keep multiplicities in the denominator.
    sums = np.zeros((len(tasks), len(groups)))
    counts = np.zeros_like(sums)
    for value, task, group in zip(values, task_ids, cluster_ids):
        index = tasks[task], groups[group]
        sums[index] += value
        counts[index] += 1
    weights = multiplier_weights(len(groups), seed, replicates)
    draws = np.zeros(replicates)
    for totals, sizes in zip(sums, counts):
        observed = sizes > 0
        w = weights[:, observed]
        draws += np.einsum("ij,j->i", w, totals[observed]) / np.einsum("ij,j->i", w, sizes[observed])
    return draws / len(tasks)

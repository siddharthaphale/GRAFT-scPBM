"""Randomise STRING while matching the number of neighbours in each target role."""

from collections import defaultdict

import numpy as np
from scipy import sparse

from .settings import GraphSettings


def neighbour_counts(adjacency: sparse.csr_matrix, roles: np.ndarray) -> np.ndarray:
    """Count neighbours before adding the gene itself to each neighbourhood.

    Args:
        adjacency (sparse.csr_matrix): Simple undirected graph.
        roles (np.ndarray): Node codes for candidate, query and other genes.

    Returns:
        np.ndarray: Counts of the three neighbour roles for each node.
    """
    return (adjacency @ np.eye(3)[roles]).astype(np.int64)


def label_groups(index: np.ndarray, roles: np.ndarray, counts: np.ndarray) -> list[list[int]]:
    """Group mapped targets by role and the three neighbour counts.

    Args:
        index (np.ndarray): Node indices in candidate then query order.
        roles (np.ndarray): Role of each node, including the last unmapped row.
        counts (np.ndarray): Neighbour counts for each role and node.

    Returns:
        list[list[int]]: Interchangeable target indices in order of first appearance.
    """
    groups = defaultdict(list)
    for position, node in enumerate(index):
        if node != len(roles) - 1:
            groups[(roles[node], *counts[node])].append(position)
    return list(groups.values())


def permute_labels(
    groups: list[list[int]], target_count: int, settings: GraphSettings, draw: int
) -> np.ndarray:
    """Shuffle labels within matched groups, leaving unmapped targets in place.

    Args:
        groups (list[list[int]]): Target positions grouped by role and degrees.
        target_count (int): Number of candidates and queries together.
        settings (GraphSettings): Random seed for the controls.
        draw (int): Zero-based index of the permutation.

    Returns:
        np.ndarray: Target positions to use in the intact similarity matrix.
    """
    rng = np.random.default_rng([settings.seed, 2, draw])
    order = np.arange(target_count)
    for members in groups:
        order[members] = rng.permutation(members)
    return order


def rewire_edges(
    edges: np.ndarray, roles: np.ndarray, settings: GraphSettings, draw: int
) -> np.ndarray:
    """Swap partners within each unordered pair of roles on a simple graph.

    Args:
        edges (np.ndarray): Sorted, distinct undirected node pairs.
        roles (np.ndarray): Role of each node in the full network.
        settings (GraphSettings): Seed and number of proposals per edge.
        draw (int): Zero-based index of the rewired network.

    Returns:
        np.ndarray: Rewired pairs with the smaller node index first.
    """
    rng = np.random.default_rng([settings.seed, 1, draw])
    table = edges.copy()
    flip = roles[edges[:, 0]] > roles[edges[:, 1]]
    table[flip] = table[flip, ::-1]
    labels = roles[table]
    for first, second in np.unique(labels, axis=0):
        rows = np.flatnonzero((labels[:, 0] == first) & (labels[:, 1] == second))
        if len(rows) < 2:
            continue
        pairs = list(map(tuple, table[rows].tolist()))
        present = set(pairs)
        proposals = settings.attempts_per_edge * len(rows)
        # Draw each column separately, including orientations for cross-role pairs.
        for i, j, reverse in zip(
            rng.integers(len(rows), size=proposals).tolist(),
            rng.integers(len(rows), size=proposals).tolist(),
            rng.integers(2, size=proposals).tolist(),
            strict=True,
        ):
            a, b = pairs[i]
            c, d = pairs[j]
            if reverse and first == second:
                c, d = d, c
            if len({a, b, c, d}) != 4:
                continue
            left = (a, d) if first != second or a < d else (d, a)
            right = (c, b) if first != second or c < b else (b, c)
            if left in present or right in present:
                continue
            present.remove(pairs[i])
            present.remove(pairs[j])
            present.update((left, right))
            pairs[i], pairs[j] = left, right
        table[rows] = pairs
    return np.sort(table, axis=1)

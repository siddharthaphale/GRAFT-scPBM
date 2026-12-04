"""STRING similarity and graph coverage for paired perturbation prediction."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .controls import label_groups, neighbour_counts, permute_labels, rewire_edges
from .settings import GraphSettings


def _check_symbols(names: Sequence[str] | np.ndarray, label: str) -> None:
    """Require an ordered list of distinct, nonempty gene symbols.

    Args:
        names (Sequence[str] | np.ndarray): Node or target symbols.
        label (str): Name of the axis in error messages.

    Returns:
        None: Raise a value error for ambiguous symbols.
    """
    if (
        isinstance(names, str)
        or len(names) == 0
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{label} must contain distinct, nonempty symbols.")


def _simple_edges(edges: np.ndarray, node_count: int) -> np.ndarray:
    """Symmetrise directed associations and remove self-links and duplicates.

    Args:
        edges (np.ndarray): Two integer rows of source and destination indices.
        node_count (int): Number of symbols in the network.

    Returns:
        np.ndarray: Lexicographically sorted undirected pairs with smaller index first.
    """
    links = np.asarray(edges)
    if (
        links.ndim != 2
        or links.shape[0] != 2
        or links.dtype.kind not in "iu"
        or np.any(links < 0)
        or np.any(links >= node_count)
    ):
        raise ValueError("Edges must be a (2, E) array of valid integer node indices.")
    low, high = np.sort(links.astype(np.int64, copy=False), axis=0)
    keep = low != high
    keys = np.unique(low[keep] * node_count + high[keep])
    return np.column_stack((keys // node_count, keys % node_count))


def _adjacency(pairs: np.ndarray, size: int) -> sparse.csr_matrix:
    """Represent each undirected link by two unit entries.

    Args:
        pairs (np.ndarray): One row per undirected link.
        size (int): Node count including a zero row for unmapped genes.

    Returns:
        sparse.csr_matrix: Symmetric adjacency without self-links.
    """
    row = np.concatenate((pairs[:, 0], pairs[:, 1]))
    column = np.concatenate((pairs[:, 1], pairs[:, 0]))
    return sparse.csr_matrix((np.ones(row.size), (row, column)), shape=(size, size))


class BiologicalGraph:
    """Compare targets through their weighted closed neighbourhoods in STRING.

    Candidate and query roles stay fixed across selections of paired anchors. All
    genes in the network can contribute to overlap, including unmeasured genes.
    """

    def __init__(
        self,
        nodes: Sequence[str] | np.ndarray,
        edges: np.ndarray,
        targets: Sequence[str] | np.ndarray,
        candidate_count: int,
        settings: GraphSettings,
    ) -> None:
        """Map targets to the network and count neighbours by role.

        Args:
            nodes (Sequence[str] | np.ndarray): Gene symbols in graph index order.
            edges (np.ndarray): Directed associations with shape (2, E).
            targets (Sequence[str] | np.ndarray): Candidate symbols followed by query symbols.
            candidate_count (int): Size of the full pool eligible to supply anchors.
            settings (GraphSettings): Seed and number of swap proposals per edge.

        Returns:
            None: Prepare the intact graph and its matched label groups.
        """
        _check_symbols(nodes, "Nodes")
        _check_symbols(targets, "Targets")
        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, (int, np.integer))
            or not 0 < candidate_count < len(targets)
        ):
            raise ValueError("The target panel needs both candidates and queries.")
        if not isinstance(settings, GraphSettings):
            raise TypeError("Use GraphSettings to specify the graph controls.")
        self._settings = settings
        self._targets = tuple(targets)
        self._candidate_count = int(candidate_count)
        self._queries = np.arange(self._candidate_count, len(targets))
        self._edges = _simple_edges(edges, len(nodes))

        # Unmapped genes share one empty row. It never receives a self-link.
        lookup = {name: i for i, name in enumerate(nodes)}
        self._index = np.array([lookup.get(name, len(nodes)) for name in targets])
        self._roles = np.full(len(nodes) + 1, 2)
        self._roles[self._index[: self._candidate_count]] = 0
        self._roles[self._index[self._queries]] = 1
        self._roles[-1] = 2
        adjacency = _adjacency(self._edges, len(self._roles))
        self._counts = neighbour_counts(adjacency, self._roles)
        self._groups = label_groups(self._index, self._roles, self._counts)
        self._intact = self._weighted_rows(adjacency)
        self._rewired: dict[int, sparse.csr_matrix] = {}
        self._permutations: dict[int, np.ndarray] = {}

    def check_panel(self, targets: np.ndarray, candidates: int, settings: GraphSettings) -> None:
        """Check target order and control settings against a response panel.

        Args:
            targets (np.ndarray): Ordered symbols in the response matrices.
            candidates (int): Number of candidate anchors before the queries.
            settings (GraphSettings): Expected network control settings.

        Returns:
            None: Raise for a different panel or graph specification.
        """
        if candidates != self._candidate_count or tuple(targets) != self._targets:
            raise ValueError("Graph targets and candidate positions must match the response panel.")
        if self._settings != settings:
            raise ValueError("Graph and comparison settings disagree.")

    def _weighted_rows(self, adjacency: sparse.csr_matrix) -> sparse.csr_matrix:
        """Downweight frequent neighbours using all candidate genes.

        Args:
            adjacency (sparse.csr_matrix): Undirected network with a final empty row.

        Returns:
            sparse.csr_matrix: Unit vectors of closed neighbourhoods or zero for missing genes.
        """
        loops = sparse.diags(np.r_[np.ones(adjacency.shape[0] - 1), 0.0])
        closed = (adjacency + loops)[self._index].sorted_indices()
        frequency = closed[: self._candidate_count].sum(axis=0).A1
        weight = 1 + np.log((1 + self._candidate_count) / (1 + frequency))
        return normalize(closed.multiply(weight).tocsr())

    def _anchors(self, anchors: Sequence[int] | np.ndarray) -> np.ndarray:
        """Check the requested subset of the candidate pool without sorting it.

        Args:
            anchors (Sequence[int] | np.ndarray): Ordered candidate positions.

        Returns:
            np.ndarray: Distinct integer indices into the candidate pool.
        """
        selected = np.asarray(anchors)
        if (
            selected.ndim != 1
            or not selected.size
            or selected.dtype.kind not in "iu"
            or any(isinstance(index, (bool, np.bool_)) for index in anchors)
            or np.any(selected < 0)
            or np.any(selected >= self._candidate_count)
            or len(np.unique(selected)) != len(selected)
        ):
            raise ValueError("Anchors must be distinct indices into the candidate pool.")
        return selected.astype(np.intp, copy=False)

    def _rewired_rows(self, draw: int) -> sparse.csr_matrix:
        """Reuse sparse target rows across anchor sets on the same rewired graph.

        Args:
            draw (int): Zero-based index of the rewired network.

        Returns:
            sparse.csr_matrix: Weighted rows for a graph with the original role degrees.
        """
        if draw not in self._rewired:
            pairs = rewire_edges(self._edges, self._roles, self._settings, draw)
            adjacency = _adjacency(pairs, len(self._roles))
            if (
                np.any(adjacency.diagonal())
                or np.any(adjacency.data != 1)
                or not np.array_equal(neighbour_counts(adjacency, self._roles), self._counts)
            ):
                raise ValueError("Rewiring changed graph simplicity or neighbour counts.")
            self._rewired[draw] = self._weighted_rows(adjacency)
        return self._rewired[draw]

    def similarities(
        self,
        anchors: Sequence[int] | np.ndarray,
        *,
        control: Literal["intact", "rewire", "permutation"] = "intact",
        draw: int = 0,
    ) -> np.ndarray:
        """Compare selected anchors and every query to the same ordered anchors.

        Args:
            anchors (Sequence[int] | np.ndarray): Ordered candidate positions.
            control (str): Intact STRING, rewired links or matched label permutation.
            draw (int): Zero-based control index shared across anchor sets.

        Returns:
            np.ndarray: Cosines with anchors then queries in rows and anchors in columns.
        """
        selected = self._anchors(anchors)
        if isinstance(draw, bool) or not isinstance(draw, (int, np.integer)) or draw < 0:
            raise ValueError("A control draw must be a nonnegative integer.")
        rows = np.concatenate((selected, self._queries))
        features = self._intact
        if control == "rewire":
            features = self._rewired_rows(int(draw))
        elif control == "permutation":
            # Permuting within roles preserves the candidate frequencies exactly.
            if draw not in self._permutations:
                self._permutations[draw] = permute_labels(
                    self._groups, len(self._index), self._settings, int(draw)
                )
            rows = self._permutations[draw][rows]
        elif control != "intact":
            raise ValueError("Choose intact, rewire or permutation.")
        sample = features[rows]
        return (sample @ sample[: len(selected)].T).toarray()

    def full_similarity(self, anchors: Sequence[int] | np.ndarray) -> np.ndarray:
        """Include query-to-query cosines for graph error propagation.

        Args:
            anchors (Sequence[int] | np.ndarray): Ordered candidate positions.

        Returns:
            np.ndarray: Symmetric intact STRING matrix ordered by anchors then queries.
        """
        selected = self._anchors(anchors)
        sample = self._intact[np.concatenate((selected, self._queries))]
        return (sample @ sample.T).toarray()

    def coverage(self, anchors: Sequence[int] | np.ndarray) -> np.ndarray:
        """Classify each query by its strongest link to the selected anchors.

        Args:
            anchors (Sequence[int] | np.ndarray): Ordered candidate positions.

        Returns:
            np.ndarray: Zero for no overlap, one for shared neighbours only, two for a direct link.
        """
        selected = self._anchors(anchors)
        query = self._intact[self._queries]
        direct = query[:, self._index[selected]].getnnz(axis=1) > 0
        overlap = (query @ self._intact[selected].T).getnnz(axis=1) > 0
        return np.select([direct, overlap], [2, 1], default=0)

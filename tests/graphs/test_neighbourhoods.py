"""Small networks with explicit similarities and matched randomisations."""

import unittest

import numpy as np
from pydantic import ValidationError

from graft.graphs import BiologicalGraph, GraphSettings


class NeighbourhoodTests(unittest.TestCase):
    """Check graph construction independently of response fitting."""

    def test_full_candidate_frequencies(self) -> None:
        """Include the unselected candidate in the frequency of the shared neighbour.

        Returns:
            None: Compare the weighted cosine with its analytic value.
        """
        nodes = ["A", "B", "Q", "U"]
        edges = np.array([[0, 1, 2, 3, 2, 0], [3, 3, 3, 0, 2, 3]])
        graph = BiologicalGraph(nodes, edges, ["A", "B", "Q", "absent"], 2, GraphSettings())
        # Both candidates contain U. Only A contains A and neither contains Q.
        a = 1 + np.log(3 / 2)
        q = 1 + np.log(3)
        overlap = 1 / np.sqrt((1 + a**2) * (1 + q**2))
        np.testing.assert_allclose(graph.similarities([0]), [[1], [overlap], [0]])
        np.testing.assert_array_equal(graph.coverage([0]), [1, 0])

    def test_direct_links_take_precedence(self) -> None:
        """Distinguish a direct link, shared neighbour, isolated gene and missing symbol.

        Returns:
            None: Compare coverage for two selections and check both similarity layouts.
        """
        nodes = ["A", "B", "D", "S", "U", "Z"]
        targets = ["A", "B", "D", "S", "absent", "Z"]
        edges = np.array([[0, 1, 3, 2], [2, 4, 4, 4]])
        graph = BiologicalGraph(nodes, edges, targets, 2, GraphSettings())
        np.testing.assert_array_equal(graph.coverage([1, 0]), [2, 1, 0, 0])
        np.testing.assert_array_equal(graph.coverage([0]), [2, 0, 0, 0])
        square = graph.full_similarity([1, 0])
        np.testing.assert_allclose(square, square.T)
        np.testing.assert_allclose(square[:, :2], graph.similarities([1, 0]))
        np.testing.assert_allclose(square.diagonal(), [1, 1, 1, 1, 0, 1])
        self.assertGreater(square[3, 0], 0.0)
        self.assertEqual(square[3, 1], 0.0)
        with self.assertRaises(ValueError):
            graph.coverage([False, 1])

    def test_permutation_matches_roles_and_degrees(self) -> None:
        """Permute two equal-degree groups in target order while fixing unmatched rows.

        Returns:
            None: Check the permutation against a direct reindexing of the intact matrix.
        """
        nodes = ["A", "B", "C", "X", "Y", "Z", "U"]
        edges = np.array([[0, 1, 2, 2], [3, 4, 5, 6]])
        settings = GraphSettings(seed=37)
        targets = ["B", "A", "C", "Y", "X", "Z", "absent"]
        graph = BiologicalGraph(nodes, edges, targets, 3, settings)
        intact = graph.full_similarity([0, 1, 2])
        for draw in range(3):
            rng = np.random.default_rng([settings.seed, 2, draw])
            order = np.arange(len(targets))
            order[:2] = rng.permutation([0, 1])
            order[2:3] = rng.permutation([2])
            order[3:6] = rng.permutation([3, 4, 5])
            expected = intact[np.ix_(order, order[:3])]
            actual = graph.similarities([0, 1, 2], control="permutation", draw=draw)
            np.testing.assert_allclose(actual, expected)

    def test_rewiring_matches_partner_swaps(self) -> None:
        """On a perfect matching, each proposal simply exchanges two query partners.

        Returns:
            None: Verify the seed, proposal count and reuse under a new anchor order.
        """
        nodes = ["A", "B", "C", "X", "Y", "Z"]
        edges = np.array([[0, 1, 2], [3, 4, 5]])
        settings = GraphSettings(seed=19, attempts_per_edge=3)
        graph = BiologicalGraph(nodes, edges, nodes, 3, settings)
        rng = np.random.default_rng([settings.seed, 1, 2])
        first_edges = rng.integers(3, size=3 * settings.attempts_per_edge)
        second_edges = rng.integers(3, size=3 * settings.attempts_per_edge)
        partners = np.arange(3)
        for first, second in zip(first_edges, second_edges, strict=True):
            partners[first], partners[second] = partners[second], partners[first]
        matching = np.eye(3)[:, partners]
        for anchors in ([0, 1, 2], [2, 0]):
            actual = graph.similarities(anchors, control="rewire", draw=2)
            np.testing.assert_allclose(actual[len(anchors) :], matching[:, anchors])

    def test_invalid_graph_inputs(self) -> None:
        """Keep malformed controls, duplicate anchors and queries out of the fitting set.

        Returns:
            None: Check validation at graph construction and anchor selection.
        """
        with self.assertRaises(ValidationError):
            GraphSettings(seed=True)
        nodes = ["A", "Q"]
        with self.assertRaises(ValueError):
            BiologicalGraph(nodes, np.array([[0], [2]]), nodes, 1, GraphSettings())
        graph = BiologicalGraph(nodes, np.array([[0], [1]]), nodes, 1, GraphSettings())
        for anchors in ([0, 0], [1], [0.0], [False], []):
            with self.assertRaises(ValueError):
                graph.similarities(anchors)
        with self.assertRaises(ValueError):
            graph.similarities([0], control="permutation", draw=-1)

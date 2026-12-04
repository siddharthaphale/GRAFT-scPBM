"""Numerical checks of the model components on small, known examples."""

import unittest
from importlib.util import find_spec

import numpy as np

from graft.models import aggregate_messages, agreement
from graft.models.responses import Calibration


class ResponseTests(unittest.TestCase):
    """Check independently derived predictions and agreement bounds."""

    def test_scaled_ridge_matches_primal(self) -> None:
        """Compare dual regression to the centred feature-space formula.

        Returns:
            None: Check the penalty scaling and the predicted correction.
        """
        rng = np.random.default_rng(37)
        x = rng.normal(size=(14, 4))
        y = rng.normal(size=x.shape)
        q = rng.normal(size=(5, 4))
        model = Calibration.fit(x, y, 3.0)
        centred = x - x.mean(axis=0)
        penalty = 0.1
        effective = penalty * np.square(centred).sum() / len(x)
        weights = np.linalg.solve(
            centred.T @ centred + effective * np.eye(x.shape[1]), centred.T @ model.residual
        )
        predicted = model.linear_kernel(q) @ model.ridge_coefficients(penalty)
        np.testing.assert_allclose(predicted, (q - x.mean(axis=0)) @ weights, atol=1e-11)

    def test_agreement_is_clipped_per_query(self) -> None:
        """Include positive, opposite and vanishing source halves.

        Returns:
            None: Verify each query receives its own bounded coefficient.
        """
        first = np.array([[1.0], [1.0], [0.0], [0.5]])
        second = np.array([[2.0], [-1.0], [0.0], [0.5]])
        full = np.array([[1.0], [1.0], [0.0], [1.0]])
        np.testing.assert_allclose(agreement(first, second, full), [1, 0, 0, 0.25])
        with self.assertRaises(ValueError):
            agreement(first[:1], second, full)

    def test_shared_neighbour_reverses_the_message(self) -> None:
        """Reproduce the sign change in the worked example.

        Returns:
            None: Check both directions of the first readout correction.
        """
        residual = np.array([[0.08], [-0.06], [-0.02]])
        cosine = np.array([[0.90, 0.75, -0.85]])
        graph = np.array([[0.0, 1.0 / 3, 0.0]])
        without = aggregate_messages(residual, cosine, np.zeros_like(graph), 4.0)
        with_graph = aggregate_messages(residual, cosine, graph, 4.0)
        np.testing.assert_allclose(without, 0.0304, atol=1e-4)
        np.testing.assert_allclose(with_graph, -0.0146, atol=1e-4)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("torch_geometric"), "Requires PyTorch Geometric"
    )
    def test_pyg_matches_dense_aggregation(self) -> None:
        """Check receiving-query normalisation on a rectangular bipartite graph.

        Returns:
            None: Verify all messages on two queries and three anchors.
        """
        import torch

        from graft.models.residual_messages import AnchorMessages

        rng = np.random.default_rng(51)
        residual = rng.normal(size=(3, 4))
        similarity = rng.uniform(-1, 1, size=(2, 3))
        graph = rng.uniform(size=(2, 3))
        expected = aggregate_messages(residual, similarity, graph, 4.0)
        tensors = [torch.from_numpy(x) for x in (residual, similarity, graph)]
        actual = AnchorMessages()(*tensors, beta=4.0)
        torch.testing.assert_close(actual, torch.from_numpy(expected))

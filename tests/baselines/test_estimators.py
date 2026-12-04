"""Small paired examples for regression, graph correction and descriptor transport."""

import unittest

import numpy as np
import torch
from pydantic import ValidationError

from graft.baselines import BaselineEstimator, BaselineSettings
from graft.baselines.ridge import _diffusion


class BaselineTests(unittest.TestCase):
    """Check the adaptations before external source agreement scaling."""

    def test_zo1_stages(self) -> None:
        """Compare both shrinkage stages with a one-dimensional calculation.

        Returns:
            None: Check the intercept and unscaled penalties.
        """
        estimator = BaselineEstimator(BaselineSettings())
        x = np.array([[2.0], [4.0]])
        y = np.array([[3.0], [7.0]])
        actual = estimator.predict_zo1(x, y, np.array([[3.0], [4.0]]))
        diagonal = 4 / 2.1
        residual = (4 - 2 * diagonal) / 12
        np.testing.assert_allclose(actual, [[5], [5 + diagonal + residual]])

    def test_harmonic_extension(self) -> None:
        """Check indirect propagation and components with no measured errors.

        Returns:
            None: Compare weights on a path and an isolated node.
        """
        graph = np.eye(5)
        graph[0, 2] = graph[2, 3] = graph[3, 1] = 1.0
        weights = _diffusion(graph + graph.T, np.arange(2), np.arange(2, 5))
        np.testing.assert_allclose(weights, [[2 / 3, 1 / 3], [1 / 3, 2 / 3], [0, 0]])

    def test_direct_ridge_without_neighbours(self) -> None:
        """Recover the trace-scaled primal ridge when all graph components are isolated.

        Returns:
            None: Compare the graph-corrected prediction with the primal solution.
        """
        rng = np.random.default_rng(17)
        x, y, query = rng.normal(size=(3, 12, 4))
        estimator = BaselineEstimator(BaselineSettings(ridge_penalties=(0.1,)))
        actual = estimator.predict_correct_and_smooth(x, y, query, np.arange(12) % 3, np.eye(24))
        source = x - x.mean(axis=0)
        gram = source.T @ source
        penalty = 0.1 * np.trace(gram) / len(x)
        weights = np.linalg.solve(gram + penalty * np.eye(4), source.T @ (y - y.mean(axis=0)))
        expected = y.mean(axis=0) + (query - x.mean(axis=0)) @ weights
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_matched_benchmarks(self) -> None:
        """Check covariance transport, identical views and the neural predictor's seed.

        Returns:
            None: Verify raw forecasts for a small common panel.
        """
        settings = BaselineSettings(
            genept_components=3,
            genept_power=1,
            response_rank=2,
            hidden_width=5,
            max_rounds=1,
            epochs_per_round=1,
            kipert_penalties=(0.1,),
            relay_penalties=(1.0,),
        )
        estimator = BaselineEstimator(settings)
        rng = np.random.default_rng(20)
        x, y = rng.normal(size=(2, 12, 4))
        query = rng.normal(size=(3, 4))
        features = rng.uniform(size=(15, 5))
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        gram = features @ features.T
        kernels = {name: gram for name in ("genept", "go", "reactome", "string")}
        descriptors = estimator.genept_coordinates(gram, len(x), 31)
        np.testing.assert_allclose(descriptors[:12].mean(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(descriptors[:12].std(axis=0), 1.0, atol=1e-6)
        covariances = np.stack([np.eye(4), 4 * np.eye(4)])
        inputs = (x, y, query, np.arange(12) % 3, kernels, covariances, 31, descriptors)
        state = torch.get_rng_state()
        predictions = estimator.predict_benchmarks(*inputs)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        repeated = estimator.predict_benchmarks(*inputs)
        self.assertEqual(len(predictions), 10)
        for name, prediction in predictions.items():
            self.assertEqual(prediction.shape, query.shape)
            np.testing.assert_allclose(prediction, repeated[name])
        np.testing.assert_allclose(predictions["kipert_bures"], 2 * query, atol=1e-10)
        centred = features - features[:12].mean(axis=0)
        for method, view, penalty in (("kipert", centred, 0.1), ("relay", features, 1.0)):
            weights = np.linalg.solve(
                view[:12].T @ view[:12] + penalty * np.eye(5),
                view[:12].T @ (y - y.mean(axis=0)),
            )
            expected = y.mean(axis=0) + view[12:] @ weights
            np.testing.assert_allclose(predictions[method], expected, atol=1e-10)

    def test_input_contracts(self) -> None:
        """Reject invalid settings, unmatched anchors and incomplete graph axes.

        Returns:
            None: Confirm that malformed inputs fail before fitting.
        """
        with self.assertRaises(ValidationError):
            BaselineSettings(batch_size=True)
        with self.assertRaises(ValidationError):
            BaselineSettings(relay_penalties=())
        estimator = BaselineEstimator(BaselineSettings())
        x = np.ones((12, 2))
        with self.assertRaises(ValueError):
            estimator.predict_zo1(x, x[1:], x[:1])
        with self.assertRaises(ValueError):
            estimator.predict_correct_and_smooth(x, x, x[:1], np.arange(12) % 3, np.eye(12))
        with self.assertRaises(ValueError):
            estimator.predict_correct_and_smooth(x, x, x[:1], np.zeros(12), np.eye(13))

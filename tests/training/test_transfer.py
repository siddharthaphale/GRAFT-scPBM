"""Recovery, exclusion and invariance checks for nested response transfer."""

import unittest

import numpy as np
from pydantic import ValidationError

from graft.training import TransferEstimator, TransferSettings
from graft.training.selection import mixture_weight, prior_weights


class TransferTests(unittest.TestCase):
    """Verify the fitted model without access to research data."""

    def setUp(self) -> None:
        """Create paired anchors and disjoint source queries.

        Returns:
            None: Set the fixture on this test instance.
        """
        rng = np.random.default_rng(12)
        self.source = rng.normal(size=(18, 4))
        self.destination = rng.normal(size=(18, 4))
        self.queries = rng.normal(size=(5, 4))
        self.folds = np.arange(len(self.source)) % 3
        self.rho = np.linspace(0.0, 1.0, len(self.queries))
        self.graph = rng.uniform(size=(len(self.source) + len(self.queries), len(self.source)))
        self.estimator = TransferEstimator(
            TransferSettings(penalties=(0.1, 1.0), inverse_temperatures=(1.0, 4.0))
        )

    def test_affine_recovery_and_agreement(self) -> None:
        """Recover a common slope and apply agreement to the whole prediction.

        Returns:
            None: Verify ridge and attention branches retain exact calibration.
        """
        fitted = self.estimator.fit(self.source, 1.5 * self.source + 0.03, self.folds)
        expected = self.rho[:, None] * (1.5 * self.queries + 0.03)
        ridge = fitted.predict_ridge(self.queries, self.rho)
        combined = fitted.predict(self.queries, self.graph[len(self.source) :], self.rho)
        np.testing.assert_allclose(ridge, expected, atol=1e-12)
        np.testing.assert_allclose(combined, expected, atol=1e-12)

    def test_held_outcomes_do_not_enter_their_own_predictions(self) -> None:
        """Perturb one validation fold and compare its nested predictions.

        Returns:
            None: Check response fitting and the unweighted graph correction.
        """
        changed = self.destination.copy()
        held = self.folds == 0
        changed[held] += 7.0
        first = self.estimator.fit(self.source, self.destination, self.folds)
        second = self.estimator.fit(self.source, changed, self.folds)
        np.testing.assert_allclose(first._validation[0][held], second._validation[0][held])
        np.testing.assert_allclose(
            first._held_increment(self.graph)[held], second._held_increment(self.graph)[held]
        )

    def test_graph_weight_is_fitted_before_shrinkage(self) -> None:
        """Reconstruct the adaptive prediction from two fixed forecasts.

        Returns:
            None: Check the weight depends only on the anchor block.
        """
        fitted = self.estimator.fit(self.source, self.destination, self.folds)
        n = len(self.source)
        omitted = fitted.predict(self.queries, None, self.rho)
        fixed = fitted.predict(self.queries, self.graph[n:], self.rho)
        weight = fitted.graph_weight(self.graph[:n])
        adaptive = fitted.predict_adaptive(self.queries, self.graph, self.rho)
        np.testing.assert_allclose(adaptive, omitted + weight * (fixed - omitted), atol=1e-12)
        zero = np.zeros_like(self.graph)
        np.testing.assert_allclose(
            fitted.predict_with_priors(self.queries, zero, zero, self.graph, self.rho),
            adaptive,
            atol=1e-12,
        )

    def test_weight_endpoints_and_joint_reference(self) -> None:
        """Recover known convex and independently bounded reference coefficients.

        Returns:
            None: Verify exact endpoints and a jointly fitted two-term reference.
        """
        base = np.zeros((3, 2))
        first = np.array([[1, 0], [0, 0], [0, 0]])
        second = np.array([[0, 0], [0, 1], [0, 0]])
        self.assertEqual(mixture_weight(base, first, -first), 0.0)
        self.assertEqual(mixture_weight(base, first, 2 * first), 1.0)
        actual = 0.7 * first + 0.8 * second + np.array([[0, 0.5], [0.5, 0], [0, 0]])
        weights = prior_weights(base, first, second, actual, 1e-11)
        np.testing.assert_allclose(weights, [0.7, 0.8], atol=1e-5)

    def test_invalid_folds_and_inputs(self) -> None:
        """Reject missing folds, nonfinite profiles and incompatible graph axes.

        Returns:
            None: Confirm invalid data fail before producing predictions.
        """
        with self.assertRaises(ValidationError):
            TransferSettings(folds=True)
        with self.assertRaises(ValidationError):
            TransferSettings(inverse_temperatures=())
        settings = TransferSettings.model_validate({"penalties": [1.0, 0.1]})
        self.assertEqual(settings.penalties, (1.0, 0.1))
        with self.assertRaises(ValidationError):
            TransferSettings.model_validate({"penalties": ["0.1"]})
        with self.assertRaises(ValueError):
            self.estimator.fit(self.source, self.destination, self.folds.astype(float))
        with self.assertRaises(ValueError):
            self.estimator.fit(self.source, self.destination, self.folds % 2)
        with self.assertRaises(ValueError):
            self.estimator.fit(self.source, self.destination * np.nan, self.folds)
        fitted = self.estimator.fit(self.source, self.destination, self.folds)
        with self.assertRaises(ValueError):
            fitted.predict(self.queries, self.graph, self.rho)
        with self.assertRaises(ValueError):
            fitted.predict(self.queries, None, self.rho + 1.0)

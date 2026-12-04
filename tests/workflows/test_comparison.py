"""Test paired predictions, network controls and scores on known response profiles."""

import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from graft.baselines import BaselineEstimator
from graft.data_loaders import BiologicalPriors, PairedProfiles
from graft.evaluation import profile_scores
from graft.graphs import BiologicalGraph
from graft.settings import ComparisonSettings
from graft.training import TransferSettings
from graft.workflows import TransferComparison


class TransferComparisonTests(unittest.TestCase):
    """Use a known twofold response law and three queries with distinct reliability."""

    def setUp(self) -> None:
        """Associate each query with a different anchor in a small graph.

        Returns:
            None: Set a common comparison for the synthetic panel.
        """
        settings = ComparisonSettings(
            seed=7,
            anchor_sets=1,
            additional_sets=1,
            primary_controls=1,
            expanded_controls=2,
            bootstrap_draws=10,
            confidence=0.95,
            transfer=TransferSettings(penalties=(0.1,), inverse_temperatures=(2.0,)),
        )
        source = np.random.default_rng(18).normal(size=(12, 3))
        targets = np.array([f"target_{index}" for index in range(15)])
        self.profiles = PairedProfiles(
            targets=targets,
            readouts=np.array(["X", "Y", "Z"]),
            anchor_source=source,
            anchor_destination=2 * source,
            query_source=np.eye(3),
            agreement=np.array([0.0, 0.5, 1.0]),
            groups=np.array([1, 1, 2]),
            folds=np.arange(12) % 3,
            anchors=np.arange(12)[None, :],
        )
        edges = np.array([[0, 1, 2], [12, 13, 14]])
        graph = BiologicalGraph(targets, edges, targets, 12, settings.graph)
        self.comparison = TransferComparison(profiles=self.profiles, graph=graph, settings=settings)
        self.priors = BiologicalPriors(
            genept=np.eye(15),
            biological_processes=np.eye(15),
            reactome=np.eye(15),
            genept_coordinates=np.ones((15, settings.baselines.genept_components)),
        )

    def test_agreement_and_scoring(self) -> None:
        """Recover the law and retain the zero-agreement query in the gallery.

        Returns:
            None: Check shrinkage, immutable predictions and query-level scores.
        """
        predictions = self.comparison.predict(
            adaptive=True, include_references=True, include_zero=True
        )
        truth = 2 * self.profiles.query_source
        expected = self.profiles.agreement[:, None] * truth
        for name in ("calibrated_ridge", "response_only", "fixed_string", "fitted_string"):
            np.testing.assert_allclose(predictions.methods[name][0], expected, atol=1e-12)
        for name in ("zo1", "correct_and_smooth"):
            np.testing.assert_allclose(predictions.methods[name][0, 0], 0.0)
        with self.assertRaises(TypeError):
            predictions.methods["fixed_string"] = truth[None, :]
        with self.assertRaises(ValueError):
            predictions.methods["fixed_string"][0, 1] = 0.0
        with self.assertRaises(ValueError):
            predictions.score(truth[:-1])
        scores = predictions.score(truth)
        errors = np.array([2.0, 1.0, 0.0]) / np.sqrt(3)
        np.testing.assert_allclose(scores.errors("fixed_string"), errors, atol=1e-12)
        np.testing.assert_allclose(scores.ranks("fixed_string"), [0.5, 1.0, 1.0])
        np.testing.assert_allclose(scores.ranks("zero"), 0.5)
        summary = scores.summary(mask=np.array([False, True, True]))
        self.assertAlmostEqual(summary["fixed_string"]["rmse"], errors[1:].mean())
        effects = scores.coverage_effects()
        self.assertEqual(effects["direct"]["coverage"], 100.0)
        self.assertIsNone(effects["neither"]["gain"])

    def test_controls_and_annotation_reference(self) -> None:
        """Check that each alternative graph receives the same paired fit.

        Returns:
            None: Compare graph-wise errors with full gallery scoring.
        """
        truth = 2 * self.profiles.query_source
        for control, adaptive in (("permutation", True), ("rewire", False)):
            panel = self.comparison.predict_control(control, 0, adaptive=adaptive)
            errors = self.comparison.control_errors(truth, control, 1, adaptive=adaptive)
            np.testing.assert_allclose(errors[0], panel.score(truth).errors(control))
        augmented = self.comparison.predict_with_priors(self.priors)
        expected = self.profiles.agreement[:, None] * truth
        for name in ("annotations", "annotations_string"):
            np.testing.assert_allclose(augmented.methods[name][0], expected, atol=1e-12)

    def test_benchmark_inputs_and_shrinkage(self) -> None:
        """Separate the common agreement adjustment from individual baseline models.

        Returns:
            None: Check the full graph layout and a single application of agreement.
        """
        raw = self.profiles.query_source
        covariances = np.stack((np.eye(3), np.eye(3)))
        with patch.object(
            BaselineEstimator, "predict_benchmarks", return_value={"zo1": raw}
        ) as fit:
            predictions = self.comparison.predict_benchmarks(self.priors, covariances)
        fit.assert_called_once()
        graph = fit.call_args.args[4]["string"]
        self.assertEqual(graph.shape, (15, 15))
        np.testing.assert_allclose(graph, graph.T)
        expected = self.profiles.agreement[:, None] * raw
        np.testing.assert_allclose(predictions.methods["zo1"][0], expected)

    def test_change_directions_use_independent_measurements(self) -> None:
        """Supply orthogonal shifts so that each shuffled match can be identified.

        Returns:
            None: Check unit agreement, the anchor mean and common permutation.
        """
        first = np.eye(3)
        changes = self.comparison.change_cosines(first, -first, np.zeros_like(first))
        np.testing.assert_allclose(changes["fixed_string"], 1.0)
        np.testing.assert_allclose(changes["response_only"], 1.0)
        mean_shift = self.profiles.anchor_source.mean(axis=0)
        np.testing.assert_allclose(changes["constant"][0], mean_shift / np.linalg.norm(mean_shift))
        order = np.random.default_rng([self.comparison.settings.seed, 8203]).permutation(3)
        np.testing.assert_allclose(changes["shuffled"][0], order == np.arange(3), atol=1e-12)

    def test_mismatched_network(self) -> None:
        """Keep the same number of targets but swap their order.

        Returns:
            None: Reject a graph whose symbols differ from the response order.
        """
        changed = self.profiles.model_copy(update={"targets": self.profiles.targets[::-1]})
        with self.assertRaises(ValidationError):
            TransferComparison(
                profiles=changed, graph=self.comparison.graph, settings=self.comparison.settings
            )

    def test_tied_identification(self) -> None:
        """Give one query two indistinguishable destination directions.

        Returns:
            None: Verify half credit and gallery positions across block boundaries.
        """
        observed = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
        predicted = observed.copy()
        predicted[2] = 0.0
        values = profile_scores(predicted, observed, block_size=2)
        np.testing.assert_allclose(values[:, 1], [0.75, 1.0, 0.5])

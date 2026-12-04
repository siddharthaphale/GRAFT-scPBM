"""Small component examples with independently computed paired intervals."""

import unittest

import numpy as np

from graft.evaluation.uncertainty import PairedBootstrap
from graft.settings import ComparisonSettings


class PairedBootstrapTests(unittest.TestCase):
    """Verify the resampling unit, target weights and comparison families."""

    def setUp(self) -> None:
        """Use a small sample spanning one full batch and a partial batch.

        Returns:
            None: Set up the comparison settings and unequal component sizes.
        """
        self.settings = ComparisonSettings(
            seed=19,
            anchor_sets=2,
            additional_sets=1,
            primary_controls=1,
            expanded_controls=3,
            bootstrap_draws=1021,
            confidence=0.8,
        )
        self.groups = np.array([17, 2, 17, 5, 17, 9])
        self.bootstrap = PairedBootstrap(groups=self.groups, settings=self.settings)

    def test_target_weights_and_paired_quantiles(self) -> None:
        """Compare with explicit target duplication for each sampled complex.

        Returns:
            None: Verify the point estimate and both adjusted percentile limits.
        """
        method = np.array([1.0, 3.0, 2.0, 6.0, 4.0, 1.0])
        reference = np.array([2.0, 5.0, 1.0, 9.0, 2.0, 4.0])
        results = self.bootstrap.compare(
            errors={"a": method, "b": reference, "half": reference / 2},
            contrasts={"a_vs_b": ("a", "b"), "paired": ("half", "b")},
            family_size=4,
        )
        rng = np.random.default_rng(self.settings.seed)
        sampled = rng.multinomial(4, np.full(4, 0.25), size=self.settings.bootstrap_draws)
        membership = np.array([3, 0, 3, 1, 3, 2])
        gains = []
        for counts in sampled:
            rows = np.repeat(np.arange(len(method)), counts[membership])
            gains.append(100 * (1 - method[rows].mean() / reference[rows].mean()))
        lower, upper = np.quantile(gains, [0.025, 0.975])
        actual = results["a_vs_b"]
        self.assertAlmostEqual(actual["gain"], 100 * (1 - method.mean() / reference.mean()))
        self.assertAlmostEqual(actual["lower"], lower)
        self.assertAlmostEqual(actual["upper"], upper)
        self.assertEqual(results["paired"], {"gain": 50.0, "lower": 50.0, "upper": 50.0})

    def test_invalid_comparisons(self) -> None:
        """Reject non-target axes, missing methods and impossible family sizes.

        Returns:
            None: Confirm malformed comparisons fail before resampling.
        """
        errors = {"a": np.ones(6), "b": np.ones(6)}
        contrasts = {"difference": ("a", "b")}
        for invalid in (np.ones((2, 6)), np.ones(5), np.full(6, np.nan), -np.ones(6)):
            with self.assertRaises(ValueError):
                self.bootstrap.compare({"a": invalid, "b": errors["b"]}, contrasts, 1)
        with self.assertRaises(ValueError):
            self.bootstrap.compare(errors, {"unknown": ("missing", "b")}, 1)
        for family_size in (True, 0, 1.5, "1"):
            with self.assertRaises(ValueError):
                self.bootstrap.compare(errors, contrasts, family_size)

    def test_zero_reference(self) -> None:
        """Avoid reporting a percentage against an error of zero.

        Returns:
            None: Confirm undefined reductions are rejected.
        """
        with self.assertRaises(ValueError):
            self.bootstrap.compare(
                {"a": np.ones(6), "b": np.zeros(6)}, {"difference": ("a", "b")}, 1
            )

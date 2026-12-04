"""Small galleries with analytically known ranks and network benefits."""

import unittest

import numpy as np

from graft.evaluation import PanelScores, profile_scores


class ProfileMetricsTests(unittest.TestCase):
    """Check target weighting, tie handling and coverage pooling."""

    def test_fixed_gallery(self) -> None:
        """Give a zero vector half credit and exact matches full credit across blocks.

        Returns:
            None: Verify the gallery denominator and reject mismatched inputs.
        """
        observed = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        predicted = observed.copy()
        predicted[1] = 0.0
        scores = profile_scores(predicted, observed, block_size=2)
        np.testing.assert_allclose(scores[:, 0], [0.0, 2.0 / np.sqrt(3), 0.0])
        np.testing.assert_allclose(scores[:, 1], [1.0, 0.5, 1.0])
        with self.assertRaises(ValueError):
            profile_scores(predicted[:2], observed)

    def test_pooled_coverage(self) -> None:
        """Allow the coverage of a target to change with its anchors.

        Returns:
            None: Verify conditional error and equal target weighting.
        """
        reference = np.array([[[2.0, 0.6], [1.0, 0.4]], [[3.0, 0.8], [4.0, 0.7]]])
        full = reference.copy()
        full[0, 0, 0] = 1.0
        full[1, 1, 0] = 2.0
        scores = PanelScores(
            groups=np.array([0, 1]),
            methods={"response_only": reference, "fixed_string": full},
            coverage=np.array([[2, 0], [1, 2]]),
        )
        summary = scores.summary(np.array([True, False]))
        self.assertAlmostEqual(summary["fixed_string"]["rmse"], 2.0)
        np.testing.assert_allclose(scores.ranks("response_only"), [0.7, 0.55])
        np.testing.assert_allclose(scores.errors("fixed_string"), [2.0, 1.5])
        effects = scores.coverage_effects()
        self.assertEqual(effects["direct"], {"coverage": 50.0, "gain": 50.0})
        self.assertEqual(effects["neither"]["gain"], 0.0)

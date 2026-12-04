"""Validation of the shared scientific settings."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from graft.settings import ComparisonSettings


class ComparisonSettingsTests(unittest.TestCase):
    """Check nested settings and consistency across comparison families."""

    def test_yaml_grids_and_seed(self) -> None:
        """Load a small comparison with an explicit penalty grid.

        Returns:
            None: Check grid order, graph seed and immutable settings.
        """
        with TemporaryDirectory() as folder:
            path = Path(folder) / "comparison.yaml"
            path.write_text(
                "seed: 13\n"
                "anchor_sets: 2\n"
                "additional_sets: 1\n"
                "primary_controls: 1\n"
                "expanded_controls: 3\n"
                "bootstrap_draws: 20\n"
                "confidence: 0.90\n"
                "transfer:\n"
                "  penalties: [1.0, 0.1]\n"
                "baselines:\n"
                "  ridge_penalties: [0.1, 1.0]\n",
                encoding="utf-8",
            )
            settings = ComparisonSettings.from_yaml(path)
        self.assertEqual(settings.graph.seed, 13)
        self.assertEqual(settings.transfer.penalties, (1.0, 0.1))
        self.assertEqual(settings.baselines.ridge_penalties, (0.1, 1.0))
        with self.assertRaises(ValidationError):
            settings.seed = 5

    def test_invalid_comparison_settings(self) -> None:
        """Reject incompatible control counts, implicit coercions and misspelled fields.

        Returns:
            None: Exercise both scalar and cross-field validation.
        """
        valid = {
            "seed": 2,
            "anchor_sets": 1,
            "additional_sets": 1,
            "primary_controls": 2,
            "expanded_controls": 3,
            "bootstrap_draws": 12,
            "confidence": 0.9,
        }
        for field, value in (
            ("expanded_controls", 1),
            ("confidence", 1.0),
            ("bootstrap_draws", "15"),
            ("anchor_sets", True),
            ("primary_control", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                ComparisonSettings.model_validate({**valid, field: value})

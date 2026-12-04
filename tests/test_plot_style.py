"""Checks for the optional notebook palette and figure settings."""

import unittest
from importlib.util import find_spec

import numpy as np
from pydantic import ValidationError


@unittest.skipUnless(find_spec("matplotlib"), "Requires Matplotlib")
class PlotStyleTests(unittest.TestCase):
    """Check notebook settings without creating figures."""

    def test_opaque_background_and_palette(self) -> None:
        """Inspect temporary plotting defaults and the diverging response scale.

        Returns:
            None: Verify the canvas, export and centre colour for zero change.
        """
        from matplotlib import rc_context, rcParams
        from matplotlib.colors import to_rgba

        from graft.plot_style import PlotStyle

        style = PlotStyle(height=3.2)
        with rc_context():
            style.apply()
            self.assertEqual(tuple(rcParams["figure.figsize"]), (6.4, 3.2))
            self.assertTrue(rcParams["figure.constrained_layout.use"])
            self.assertFalse(rcParams["savefig.transparent"])
            for surface in ("figure", "axes", "savefig"):
                self.assertEqual(rcParams[f"{surface}.facecolor"], "white")
            np.testing.assert_allclose(style.response_cmap()(0.5), to_rgba(style.heat[2]))

    def test_invalid_style(self) -> None:
        """Require valid colours and positive dimensions.

        Returns:
            None: Reject malformed plotting settings before applying them.
        """
        from graft.plot_style import PlotStyle

        with self.assertRaises(ValidationError):
            PlotStyle(blue="unknown-colour")
        with self.assertRaises(ValidationError):
            PlotStyle(width=0.0)

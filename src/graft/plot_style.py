"""Shared typography and colours for the notebooks."""

from matplotlib import cycler, rcParams
from matplotlib.colors import LinearSegmentedColormap, is_color_like
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt, field_validator


class PlotStyle(BaseModel):
    """A single-column canvas and the palette used for perturbation comparisons."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, validate_default=True, allow_inf_nan=False
    )

    width: PositiveFloat = 6.4
    height: PositiveFloat = 4.4
    dpi: PositiveInt = 110
    export_dpi: PositiveInt = 300
    blue: str = "#0072B2"
    orange: str = "#E69F00"
    green: str = "#009E73"
    grey: str = "#6E7880"
    ink: str = "#333333"
    rule: str = "#D0D5D9"
    background: str = "white"
    heat: tuple[str, str, str, str, str] = (
        "#0573B1",
        "#AED7EA",
        "#F4F5F2",
        "#F7CB8E",
        "#CB5814",
    )

    @field_validator("blue", "orange", "green", "grey", "ink", "rule", "background", "heat")
    @classmethod
    def validate_colour(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        """Check all palette entries before changing plotting defaults.

        Args:
            value (str | tuple[str, ...]): A colour or a sequence of colour stops.

        Returns:
            str | tuple[str, ...]: Valid Matplotlib colour specifications.
        """
        colours = (value,) if isinstance(value, str) else value
        if not all(is_color_like(colour) for colour in colours):
            raise ValueError("Unknown Matplotlib colour.")
        return value

    def response_cmap(self) -> LinearSegmentedColormap:
        """Build a diverging scale with a neutral tile for zero expression change.

        Returns:
            LinearSegmentedColormap: Signed expression palette.
        """
        return LinearSegmentedColormap.from_list("response", self.heat, N=257)

    def apply(self) -> None:
        """Apply notebook styling without changing the active Matplotlib backend.

        Returns:
            None: Set defaults for subsequent figures in the current session.
        """
        rcParams.update(
            {
                "figure.figsize": (self.width, self.height),
                "figure.dpi": self.dpi,
                "figure.facecolor": self.background,
                "figure.autolayout": False,
                "figure.constrained_layout.use": True,
                "savefig.dpi": self.export_dpi,
                "savefig.facecolor": self.background,
                "savefig.transparent": False,
                "font.family": ["DejaVu Sans"],
                "font.size": 8,
                "mathtext.fontset": "dejavusans",
                "text.color": self.ink,
                "axes.facecolor": self.background,
                "axes.edgecolor": self.ink,
                "axes.labelcolor": self.ink,
                "axes.titlesize": 9,
                "axes.titleweight": "bold",
                "axes.labelsize": 8,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": False,
                "axes.prop_cycle": cycler(color=[self.blue, self.green, self.orange, self.grey]),
                "xtick.color": self.ink,
                "ytick.color": self.ink,
                "xtick.labelsize": 7,
                "ytick.labelsize": 7,
                "grid.color": self.rule,
                "grid.linewidth": 0.5,
                "legend.frameon": False,
                "legend.fontsize": 7,
                "image.interpolation": "nearest",
                "svg.fonttype": "none",
                "pdf.fonttype": 42,
            }
        )

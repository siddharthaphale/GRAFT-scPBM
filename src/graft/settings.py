"""Shared scientific settings for cross-context prediction."""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from graft.baselines import BaselineSettings
from graft.graphs import GraphSettings
from graft.training import TransferSettings


class ComparisonSettings(BaseModel):
    """Sampling budgets for paired measurements, graph controls and uncertainty."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    seed: int = Field(ge=0)
    anchor_sets: PositiveInt
    additional_sets: PositiveInt
    primary_controls: PositiveInt
    expanded_controls: PositiveInt
    bootstrap_draws: PositiveInt
    confidence: float = Field(gt=0, lt=1)
    transfer: TransferSettings = Field(default_factory=TransferSettings)
    baselines: BaselineSettings = Field(default_factory=BaselineSettings)

    @model_validator(mode="after")
    def check_controls(self) -> Self:
        """Check that the expanded comparison includes the original graphs.

        Returns:
            Self: Consistent control counts.
        """
        if self.expanded_controls < self.primary_controls:
            raise ValueError("Expanded controls must include all primary controls.")
        return self

    @property
    def graph(self) -> GraphSettings:
        """Use the same random seed for matched graph families.

        Returns:
            GraphSettings: Settings for sampling alternative networks.
        """
        return GraphSettings(seed=self.seed)

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        """Read and validate a comparison recipe.

        Args:
            path (Path): YAML file containing the comparison settings.

        Returns:
            Self: Validated scientific settings.
        """
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

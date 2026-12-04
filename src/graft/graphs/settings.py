"""Settings for randomising the biological network."""

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt


class GraphSettings(BaseModel):
    """Set the random seed and number of swap proposals per undirected edge."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", validate_default=True)

    seed: NonNegativeInt = 2_026_120_104
    attempts_per_edge: PositiveInt = 10

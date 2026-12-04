"""Hyperparameters for the adapted mean-response predictors."""

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, field_validator


class BaselineSettings(BaseModel):
    """Specify the regression grids, graph correction and descriptor network."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False, validate_default=True
    )

    zo1_diagonal_penalty: PositiveFloat = 0.1
    zo1_residual_penalty: PositiveFloat = 10.0
    zo1_rank_limit: PositiveInt = 128
    ridge_penalties: tuple[PositiveFloat, ...] = Field(
        default=(0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0), min_length=1
    )
    correction_limit: PositiveFloat = 3.0
    kipert_penalties: tuple[PositiveFloat, ...] = Field(default=(0.01, 0.1, 1.0), min_length=1)
    kipert_alignment_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    relay_penalties: tuple[PositiveFloat, ...] = Field(default=(0.1, 1.0), min_length=1)
    genept_power: PositiveInt = 4
    genept_components: PositiveInt = 32
    genept_iterations: PositiveInt = 6
    transport_penalties: tuple[PositiveFloat, ...] = Field(
        default=(0.001, 0.01, 0.1, 1.0, 10.0), min_length=1
    )
    response_rank: PositiveInt = 16
    hidden_width: PositiveInt = 128
    batch_size: PositiveInt = 16
    learning_rate: PositiveFloat = 0.001
    weight_decay: float = Field(default=0.0001, ge=0.0)
    epochs_per_round: PositiveInt = 3
    max_rounds: PositiveInt = 100
    patience: PositiveInt = 15

    @field_validator(
        "ridge_penalties",
        "kipert_penalties",
        "relay_penalties",
        "transport_penalties",
        mode="before",
    )
    @classmethod
    def validate_penalties(cls, values: object) -> object:
        """Keep YAML grids immutable and preserve the specified tie order.

        Args:
            values (object): Penalties before strict numerical validation.

        Returns:
            object: Tuple of candidate penalties or input for type validation.
        """
        return tuple(values) if isinstance(values, list) else values

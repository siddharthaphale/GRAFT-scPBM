"""Anchor-only model selection for the response and graph corrections."""

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax

from graft.models.responses import Calibration, ResponseBranches, ResponsePredictions


class TransferSettings(BaseModel):
    """Search grids and bounds shared by all anchor fits in a comparison."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False, validate_default=True
    )

    penalties: tuple[PositiveFloat, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0)
    inverse_temperatures: tuple[PositiveFloat, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    folds: int = Field(default=3, ge=2)
    max_slope: PositiveFloat = 3.0
    max_scale: float = Field(default=3.0, ge=1.0)
    prior_tolerance: PositiveFloat = 1e-11

    @field_validator("penalties", "inverse_temperatures", mode="before")
    @classmethod
    def freeze_grid(cls, values: object) -> object:
        """Accept YAML sequences without relaxing the checks on individual candidates.

        Args:
            values (object): Candidate values before type validation.

        Returns:
            object: Immutable candidate sequence or the original input for validation.
        """
        return tuple(values) if isinstance(values, list) else values

    @field_validator("penalties", "inverse_temperatures")
    @classmethod
    def validate_grid(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        """Require distinct candidates while preserving the order used for ties.

        Args:
            values (tuple[float, ...]): Positive finite candidates.

        Returns:
            tuple[float, ...]: Nonempty grid in selection order.
        """
        if not values or len(set(values)) != len(values):
            raise ValueError("Each grid must contain at least one candidate and no duplicates.")
        return values


def _select_scale(
    base: np.ndarray, corrections: np.ndarray, actual: np.ndarray, bound: float
) -> tuple[int, float]:
    """Select a grid entry and residual scale by mean per-anchor RMSE.

    Args:
        base (np.ndarray): Out-of-fold calibration.
        corrections (np.ndarray): Predicted residuals by candidate, anchor and readout.
        actual (np.ndarray): Destination responses in the same anchor order.
        bound (float): Upper bound for the nonnegative residual scale.

    Returns:
        tuple[int, float]: Selected candidate index and multiplier.
    """

    def loss(scale: float, delta: np.ndarray) -> float:
        """Measure error after adding a scaled correction.

        Args:
            scale (float): Trial multiplier.
            delta (np.ndarray): Residuals for a single grid entry.

        Returns:
            float: Mean per-anchor RMSE.
        """
        error = base + scale * delta - actual
        return float(np.sqrt(np.square(error).mean(axis=1)).mean())

    choices = []
    for delta in corrections:
        result = minimize_scalar(loss, args=(delta,), bounds=(0.0, bound), method="bounded")
        if not result.success or not np.isfinite(result.fun):
            raise ValueError("Residual scale optimisation failed.")
        # Keep omission and the unscaled correction as exact candidates.
        choices.append(
            min((loss(0.0, delta), 0.0), (loss(1.0, delta), 1.0), (result.fun, result.x))
        )
    index = int(np.argmin([risk for risk, _ in choices]))
    return index, float(choices[index][1])


def mixture_weight(base: np.ndarray, delta: np.ndarray, actual: np.ndarray) -> float:
    """Estimate a convex mixture on held-out anchors, including both endpoints.

    Args:
        base (np.ndarray): Predictions before introducing the new term.
        delta (np.ndarray): Difference at unit weight.
        actual (np.ndarray): Destination profiles on held anchors.

    Returns:
        float: Coefficient in [0, 1] minimising mean per-anchor RMSE.
    """
    residual = actual - base

    def loss(weight: float) -> float:
        """Evaluate one mixture weight.

        Args:
            weight (float): Fraction of the proposed difference.

        Returns:
            float: Mean per-anchor RMSE.
        """
        errors = np.linalg.norm(residual - weight * delta, axis=1)
        return float((errors / np.sqrt(base.shape[1])).mean())

    result = minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Mixture weight optimisation failed.")
    return float(min((loss(0.0), 0.0), (loss(1.0), 1.0), (result.fun, result.x))[1])


def prior_weights(
    base: np.ndarray,
    genept: np.ndarray,
    pathways: np.ndarray,
    actual: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Jointly fit the two biological corrections before testing STRING.

    Args:
        base (np.ndarray): Held-anchor predictions from paired responses.
        genept (np.ndarray): Increment from the GenePT similarity.
        pathways (np.ndarray): Increment from the combined GO and Reactome similarity.
        actual (np.ndarray): Destination profiles on held anchors.
        tolerance (float): Convergence tolerance for the bounded optimiser.

    Returns:
        np.ndarray: GenePT and pathway weights, each bounded independently in [0, 1].
    """

    def loss(weights: np.ndarray) -> float:
        """Score the jointly corrected reference.

        Args:
            weights (np.ndarray): Proposed prior coefficients.

        Returns:
            float: Mean per-anchor RMSE.
        """
        error = actual - base - weights[0] * genept - weights[1] * pathways
        return float((np.linalg.norm(error, axis=1) / np.sqrt(base.shape[1])).mean())

    result = minimize(
        loss, [0.5, 0.5], method="L-BFGS-B", bounds=[(0.0, 1.0)] * 2, tol=tolerance
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Biological prior optimisation failed.")
    corners = (np.array([a, b]) for a in (0, 1) for b in (0, 1))
    if result.fun > min(map(loss, corners)) + 1e-9:
        raise ValueError("Prior fit has higher risk than an endpoint combination.")
    return result.x


def fit_branches(
    x: np.ndarray, y: np.ndarray, folds: np.ndarray, settings: TransferSettings
) -> ResponseBranches:
    """Tune each branch using held-out calibration and refit on all supplied pairs.

    Args:
        x (np.ndarray): Source responses of the fitting anchors.
        y (np.ndarray): Corresponding destination responses.
        folds (np.ndarray): Validation label for each anchor.
        settings (TransferSettings): Common search grids and bounds.

    Returns:
        ResponseBranches: Fitted components without biological similarities.
    """
    base = np.empty_like(y)
    ridge = np.empty((len(settings.penalties), *y.shape))
    local = np.empty((len(settings.inverse_temperatures), *y.shape))
    for label in range(settings.folds):
        held = folds == label
        training = ~held
        model = Calibration.fit(x[training], y[training], settings.max_slope)
        base[held] = model.baseline(x[held])
        kernel = model.linear_kernel(x[held])
        cosine = model.cosine(x[held])
        for index, penalty in enumerate(settings.penalties):
            ridge[index, held] = kernel @ model.ridge_coefficients(penalty)
        for index, beta in enumerate(settings.inverse_temperatures):
            local[index, held] = softmax(beta * cosine, axis=1) @ model.residual
    ridge_index, ridge_scale = _select_scale(base, ridge, y, settings.max_scale)
    local_index, scale = _select_scale(base, local, y, settings.max_scale)
    penalty = settings.penalties[ridge_index]
    fitted = Calibration.fit(x, y, settings.max_slope)
    return ResponseBranches(
        calibration=fitted,
        coefficients=fitted.ridge_coefficients(penalty),
        ridge_penalty=penalty,
        ridge_scale=ridge_scale,
        beta=settings.inverse_temperatures[local_index],
        scale=scale,
    )


@dataclass(frozen=True)
class HeldPredictions:
    """Predictions on one held set with columns indexed by the complementary set."""

    training: np.ndarray
    held: np.ndarray
    predictions: ResponsePredictions


def fit_blend(
    x: np.ndarray, y: np.ndarray, folds: np.ndarray, settings: TransferSettings
) -> tuple[float, tuple[HeldPredictions, ...]]:
    """Choose the branch mixture from nested validation, preserving anchor order.

    Args:
        x (np.ndarray): Fitting source profiles.
        y (np.ndarray): Paired destination profiles.
        folds (np.ndarray): Outer fold membership.
        settings (TransferSettings): Search grids and number of folds.

    Returns:
        tuple[float, tuple[HeldPredictions, ...]]: Local weight and held branch predictions.
    """
    ridge = np.empty_like(y)
    local = np.empty_like(y)
    validation = []
    for label in range(settings.folds):
        training = np.flatnonzero(folds != label)
        held = np.flatnonzero(folds == label)
        if len(training) < settings.folds:
            raise ValueError("Too few training anchors for the nested validation folds.")
        inner = np.arange(len(training)) % settings.folds
        model = fit_branches(x[training], y[training], inner, settings)
        prediction = model.predict(x[held])
        ridge[held] = prediction.ridge
        local[held] = prediction.local
        validation.append(HeldPredictions(training, held, prediction))
    return mixture_weight(ridge, local - ridge, y), tuple(validation)

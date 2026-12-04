"""Paired uncertainty for reductions in mean per-target RMSE."""

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator, validate_call

from graft.settings import ComparisonSettings


class PairedBootstrap(BaseModel):
    """Resample CORUM components while giving each target equal weight."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    groups: np.ndarray
    settings: ComparisonSettings

    @field_validator("groups")
    @classmethod
    def validate_groups(cls, groups: np.ndarray) -> np.ndarray:
        """Check that each target belongs to a component.

        Args:
            groups (np.ndarray): CORUM component labels in query order.

        Returns:
            np.ndarray: One integer label per target.
        """
        if groups.ndim != 1 or not groups.size or groups.dtype.kind not in "iu":
            raise ValueError("Expected a nonempty vector of integer component labels.")
        return groups

    def _paired_means(self, errors: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        """Estimate target means in the original sample and paired component draws.

        Args:
            errors (np.ndarray): Per-target RMSE with one column per predictor.
            batch_size (int): Maximum number of component count vectors stored together.

        Returns:
            np.ndarray: Original means followed by bootstrap means in matching columns.
        """
        _, membership, sizes = np.unique(self.groups, return_inverse=True, return_counts=True)
        count = len(sizes)
        totals = np.zeros((count, errors.shape[1] + 1))
        totals[:, 0] = sizes
        np.add.at(totals[:, 1:], membership, errors)

        draws = self.settings.bootstrap_draws
        probabilities = np.full(count, 1.0 / count)
        rng = np.random.default_rng(self.settings.seed)
        samples = np.empty((draws + 1, totals.shape[1]))
        samples[0] = totals.sum(axis=0)
        for start in range(0, draws, batch_size):
            stop = min(start + batch_size, draws)
            weights = rng.multinomial(count, probabilities, size=stop - start)
            samples[start + 1 : stop + 1] = weights @ totals

        # Large components contribute more targets each time they are selected.
        return samples[:, 1:] / samples[:, :1]

    @validate_call(config=ConfigDict(strict=True, arbitrary_types_allowed=True))
    def compare(
        self,
        errors: dict[str, np.ndarray],
        contrasts: dict[str, tuple[str, str]],
        family_size: int,
    ) -> dict[str, dict[str, float]]:
        """Estimate paired percentage gains with Bonferroni percentile intervals.

        Average RMSE over anchor sets and randomised graphs within each query
        before supplying the error vectors. Keep the original comparison family
        size when reporting only a subset of its contrasts.

        Args:
            errors (dict[str, np.ndarray]): Predictor names mapped to target RMSE vectors.
            contrasts (dict[str, tuple[str, str]]): Labels mapped to method and reference names.
            family_size (int): Number of comparisons in the full adjustment family.

        Returns:
            dict[str, dict[str, float]]: Gain, lower and upper bounds in percent by contrast.
        """
        if not contrasts or family_size < len(contrasts):
            raise ValueError("Provide at least one contrast within the declared family size.")
        for name, values in errors.items():
            if (
                values.shape != self.groups.shape
                or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all()
                or np.any(values < 0)
            ):
                raise ValueError(f"Expected a finite nonnegative RMSE per target for {name}.")
        names = dict.fromkeys(name for pair in contrasts.values() for name in pair)
        if missing := names.keys() - errors.keys():
            raise ValueError(f"Missing RMSE vectors for {sorted(missing)}.")
        means = self._paired_means(np.column_stack([errors[name] for name in names]))
        estimates = dict(zip(names, means.T, strict=True))
        tail = (1.0 - self.settings.confidence) / (2 * family_size)
        summary = {}
        for label, (method, reference) in contrasts.items():
            if np.any(estimates[reference] <= 0.0):
                raise ValueError(f"Percentage gain is undefined for zero {reference} RMSE.")
            gain = 100.0 * (1.0 - estimates[method] / estimates[reference])
            limits = np.quantile(gain[1:], [tail, 1.0 - tail])
            point, lower, upper = np.round(np.r_[gain[0], limits], 7).tolist()
            summary[label] = {"gain": point, "lower": lower, "upper": upper}
        return summary

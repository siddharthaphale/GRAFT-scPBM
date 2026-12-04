"""A single-source PerturbMap adaptation with a local GenePT predictor."""

from copy import deepcopy

import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd
from torch import nn

from .ridge import anchor_folds
from .settings import BaselineSettings


def coordinates(
    genept: np.ndarray, n_candidates: int, seed: int, settings: BaselineSettings
) -> np.ndarray:
    """Project targets onto kernel principal components of all candidate anchors.

    Args:
        genept (np.ndarray): Raw GenePT cosine matrix, candidates then queries.
        n_candidates (int): Candidate count before sampling paired anchors.
        seed (int): Seed for the randomised singular value decomposition.
        settings (BaselineSettings): Projection dimension and power iterations.

    Returns:
        np.ndarray: Descriptors standardised using candidate moments only.
    """
    mean = genept[:n_candidates].mean(axis=0)
    centred = genept - mean[None, :] - mean[:, None] + mean[:n_candidates].mean()
    _, values, vectors = randomized_svd(
        centred[:n_candidates, :n_candidates],
        n_components=settings.genept_components,
        n_iter=settings.genept_iterations,
        random_state=seed,
    )
    if values.min() <= 0:
        raise ValueError("GenePT has insufficient positive components.")
    scores = centred[:, :n_candidates] @ vectors.T / np.sqrt(values)
    candidates = scores[:n_candidates]
    standardised = (scores - candidates.mean(axis=0)) / candidates.std(axis=0).clip(1e-8)
    return standardised.astype(np.float32)


def _transport(
    x: np.ndarray,
    y: np.ndarray,
    source: np.ndarray,
    mean: np.ndarray,
    basis: np.ndarray,
    settings: BaselineSettings,
) -> np.ndarray:
    """Map source profiles through a shared low-dimensional response space.

    Args:
        x (np.ndarray): Fitting source profiles.
        y (np.ndarray): Fitting destination profiles.
        source (np.ndarray): Source measurements of all targets.
        mean (np.ndarray): Combined mean of the fitting profiles.
        basis (np.ndarray): Orthonormal response basis fitted on the paired subset.
        settings (BaselineSettings): Transport penalty grid.

    Returns:
        np.ndarray: Candidate forecasts by penalty, target and readout.
    """
    source_mean = x.mean(axis=0)
    destination_mean = y.mean(axis=0)
    projected = (x - source_mean) @ basis
    labels = (y - destination_mean) @ basis
    gram = projected.T @ projected
    energy = max(np.trace(gram) / len(x), 1e-14)
    weights = np.stack(
        [
            np.linalg.solve(gram + penalty * energy * np.eye(len(gram)), projected.T @ labels)
            for penalty in settings.transport_penalties
        ]
    )
    intercept = mean + (destination_mean - mean) @ basis @ basis.T
    return intercept + (((source - source_mean) @ basis) @ weights) @ basis.T


def _local_predictor(
    descriptors: np.ndarray,
    y: np.ndarray,
    fit: np.ndarray,
    held: np.ndarray,
    mean: np.ndarray,
    basis: np.ndarray,
    settings: BaselineSettings,
) -> tuple[np.ndarray, float]:
    """Select a local descriptor network by decoded validation error.

    Args:
        descriptors (np.ndarray): GenePT coordinates for anchors and queries.
        y (np.ndarray): Paired destination profiles.
        fit (np.ndarray): Anchor indices used to train the network.
        held (np.ndarray): Validation anchor indices.
        mean (np.ndarray): Combined mean of the fitting profiles.
        basis (np.ndarray): Response basis fitted without the validation fold.
        settings (BaselineSettings): Network width, optimiser and stopping rule.

    Returns:
        tuple[np.ndarray, float]: Local predictions and best validation MSE.
    """
    inputs = torch.as_tensor(descriptors, dtype=torch.float32, device="cpu")
    labels = torch.as_tensor((y[fit] - mean) @ basis, dtype=torch.float32, device="cpu")
    training = inputs[fit]
    network = nn.Sequential(
        nn.LayerNorm(inputs.shape[1], device="cpu", dtype=torch.float32),
        nn.Linear(inputs.shape[1], settings.hidden_width, device="cpu", dtype=torch.float32),
        nn.GELU(),
        nn.Linear(settings.hidden_width, settings.response_rank, device="cpu", dtype=torch.float32),
    )
    optimiser = torch.optim.AdamW(
        network.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    best_loss = np.inf
    best_round = 0
    best_state = None
    for step in range(settings.max_rounds):
        for _ in range(settings.epochs_per_round):
            for batch in torch.randperm(len(fit), device="cpu").split(settings.batch_size):
                loss = nn.functional.mse_loss(network(training[batch]), labels[batch])
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
        with torch.no_grad():
            validation = network(inputs[held]).numpy() @ basis.T + mean
            risk = float(np.mean((validation - y[held]) ** 2))
        if not np.isfinite(risk):
            raise ArithmeticError("Non-finite validation loss in the local predictor.")
        if risk < best_loss:
            best_loss = risk
            best_round = step
            best_state = deepcopy(network.state_dict())
        if step - best_round >= settings.patience:
            break
    if best_state is None:
        raise ArithmeticError("The local predictor has no finite validation estimate.")
    network.load_state_dict(best_state)
    with torch.no_grad():
        return mean + network(inputs).numpy() @ basis.T, best_loss


def perturbmap(
    source: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    descriptors: np.ndarray,
    seed: int,
    settings: BaselineSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a local prediction with one validated source transport.

    Fold zero selects the network, the transport penalty and the interpolation.
    The route contributes only if the resulting validation MSE improves.

    Args:
        source (np.ndarray): Source profiles in anchor then query order.
        y (np.ndarray): Anchor destination profiles.
        folds (np.ndarray): Validation assignments for the anchors.
        descriptors (np.ndarray): GenePT coordinates in the same order as source.
        seed (int): Common initialisation and minibatch seed across anchor sets.
        settings (BaselineSettings): Response dimension, network and transport controls.

    Returns:
        tuple[np.ndarray, np.ndarray]: Local and interpolated forecasts on queries.
    """
    fit, held = next(anchor_folds(folds))
    training = np.vstack((source[fit], y[fit]))
    if settings.response_rank > min(training.shape):
        raise ValueError("Response rank exceeds the fitting matrix dimensions.")
    mean = training.mean(axis=0)
    basis = np.linalg.svd(training - mean, full_matrices=False)[2][: settings.response_rank].T
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.default_generator.manual_seed(seed)
        local, risk = _local_predictor(descriptors, y, fit, held, mean, basis, settings)
    routes = _transport(source[fit], y[fit], source, mean, basis, settings)
    errors = ((routes[:, held] - y[held]) ** 2).mean(axis=(1, 2))
    difference = routes[errors.argmin()] - local
    numerator = np.sum((y[held] - local[held]) * difference[held])
    fraction = np.clip(numerator / max(1e-15, (difference[held] ** 2).sum()), 0.0, 1.0)
    proposed = local + fraction * difference
    gain = 1 - np.mean((proposed[held] - y[held]) ** 2) / (risk + 1e-12)
    selected = proposed if gain > 0 else local
    return local[len(y) :], selected[len(y) :]

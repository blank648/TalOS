"""Float64 interval Ridge and the frozen Calibration/Validation selection rule."""

from dataclasses import dataclass

import numpy as np

from .dataset import Intervals, K_VALUES, SPLITS
from .operator import FEATURES


LAMBDA_GRID = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
PENALTY = np.r_[np.ones(2 * FEATURES), np.zeros(2)]


@dataclass(frozen=True)
class FittingTrajectory:
    seed: int
    split: str
    intervals: Intervals


@dataclass(frozen=True)
class Normalization:
    mean: np.ndarray
    std: np.ndarray
    count: int

    @property
    def scale(self):
        return np.maximum(self.std, 1e-6)


def normalization(trajectories):
    unique = [row.intervals.ticks.windows[np.unique(row.intervals.operator.ticks)] for row in trajectories]
    features = np.concatenate(unique)
    return Normalization(features.mean(axis=0), features.std(axis=0, ddof=0), len(features))


def design_block(intervals, norm):
    x = intervals.operator.design(intervals.ticks.windows, norm.mean, norm.scale)
    b = -intervals.operator.error(intervals.ticks.nominal, intervals.target)
    return x, b


def fit_candidates(x, b, intervals, grid=LAMBDA_GRID):
    x = np.asarray(x, dtype=np.float64).reshape(-1, len(PENALTY))
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if intervals <= 0 or len(x) != 2 * intervals or len(b) != len(x):
        raise ValueError("Ridge requires two rows per accepted fitting interval")
    gram, rhs = x.T @ x, x.T @ b
    diagonal = np.diag_indices_from(gram)
    intercept_rank = np.linalg.matrix_rank(x[:, -2:])
    solutions = []
    for strength in grid:
        matrix = gram.copy()
        matrix[diagonal] += intervals * strength * PENALTY
        # The positive penalty secures the feature columns. Only the two
        # unpenalized columns can create an exact augmented rank deficiency.
        if intercept_rank == 2:
            try:
                solutions.append(np.linalg.solve(matrix, rhs))
                continue
            except np.linalg.LinAlgError:
                pass
        augmented_x = np.vstack((x, np.diag(np.sqrt(intervals * strength * PENALTY))))
        solutions.append(np.linalg.lstsq(augmented_x, np.r_[b, np.zeros(len(PENALTY))], rcond=None)[0])
    return np.stack(solutions)


def residual_velocity(beta, norm, windows):
    weights = np.asarray(beta, dtype=np.float64).reshape(2, FEATURES + 1, order="F")
    return ((windows - norm.mean) / norm.scale) @ weights[:, :-1].T + weights[:, -1]


def select_lambda(scores, grid=LAMBDA_GRID):
    return min(zip(scores, grid, strict=True), key=lambda pair: (pair[0], -pair[1]))[1]


def _metrics(residuals, counts):
    losses = np.sum(residuals**2, axis=1)
    by_trajectory = np.sqrt(np.add.reduceat(losses, np.cumsum(counts) - counts) / counts)
    return {
        "interval_rmse_m_s": float(np.sqrt(losses.mean())),
        "mean_trajectory_rmse_m_s": float(by_trajectory.mean()),
        "trajectory_rmse_m_s": by_trajectory.tolist(),
    }


def fit_baselines(calibration, validation):
    """Fit on nested Calibration seeds and select exclusively on Validation."""
    for split, rows in (("calibration", calibration), ("validation", validation)):
        if tuple(row.seed for row in rows) != tuple(SPLITS[split]) or any(row.split != split for row in rows):
            raise ValueError("Baseline inputs must be exactly the preregistered Calibration and Validation seeds")
    counts = np.array([len(row.intervals.target) for row in validation], dtype=np.int64)
    nominal_errors = np.concatenate([
        row.intervals.operator.error(row.intervals.ticks.nominal, row.intervals.target) for row in validation
    ])
    baseline = {"k": 0, "residual": [0.0, 0.0], "validation": _metrics(nominal_errors, counts)}
    fitted = {}
    for k in K_VALUES:
        norm = normalization(calibration[:k])
        train_x, train_b = map(np.concatenate, zip(*(design_block(row.intervals, norm) for row in calibration[:k])))
        validation_x, validation_b = map(
            np.concatenate, zip(*(design_block(row.intervals, norm) for row in validation)))
        betas = fit_candidates(train_x, train_b, len(train_b))
        metrics = [_metrics(validation_x @ beta - validation_b, counts) for beta in betas]
        strength = select_lambda([row["interval_rmse_m_s"] for row in metrics])
        index = LAMBDA_GRID.index(strength)
        fitted[k] = (norm, {
            "k": k,
            "lambda": strength,
            "beta": betas[index].tolist(),
            "vectorization": "column_major_2x51",
            "dtype": "float64",
            "fitting_intervals": len(train_b),
            "fitting_seeds": [row.seed for row in calibration[:k]],
            "validation_seeds": [row.seed for row in validation],
            "validation": metrics[index],
            "validation_grid": [{"lambda": candidate, **row}
                                for candidate, row in zip(LAMBDA_GRID, metrics, strict=True)],
        })
    return baseline, fitted

"""Stationary log-rate residuals and count sampling for neural populations."""

import numpy as np


class PopulationDynamics:
    """Shared and channel-private AR(1) processes with unit mean multiplicative gain."""

    def __init__(self, weights, rho, variance, decay, *, seed=None):
        self.weights = np.asarray(weights, dtype=float)
        rho, variance, decay = (np.asarray(x, dtype=float) for x in (rho, variance, decay))
        if (
            rho.ndim != 1
            or variance.ndim != 1
            or decay.shape != variance.shape
            or self.weights.shape != (variance.size, rho.size)
            or not variance.size
        ):
            raise ValueError("Expected [channels, factors] weights and matching vectors")
        self.rho = np.concatenate((rho, decay))
        if (
            not all(np.isfinite(x).all() for x in (self.weights, variance, self.rho))
            or (variance < 0).any()
            or (np.abs(self.rho) >= 1).any()
        ):
            raise ValueError("Expected finite stationary dynamics and nonnegative variance")
        self.variance = variance
        self.shared_var = (self.weights**2).sum(axis=1)
        self.private_sd = np.sqrt(variance)
        self.innovation = np.sqrt(1 - self.rho**2)
        self.rng = np.random.default_rng(seed)
        self.state = self.rng.standard_normal(self.rho.size)

    def step(self, gain=1.0):
        """Draw channel multipliers for one bin, scaling only the shared process."""
        if not np.isfinite(gain) or gain < 0:
            raise ValueError("Invalid shared gain")
        self.state *= self.rho
        self.state += self.innovation * self.rng.standard_normal(self.rho.size)
        rank = self.weights.shape[1]
        z = gain * (self.weights @ self.state[:rank]) + self.private_sd * self.state[rank:]
        return np.exp(z - 0.5 * (gain**2 * self.shared_var + self.variance))


class CountSampler:
    """Mix unbiased stochastic rounding and Poisson draws per channel and bin."""

    def __init__(self, alpha, *, seed=None):
        a = np.asarray(alpha, dtype=float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError("Expected one mixing probability per channel")
        self.alpha = a
        self.rng = np.random.default_rng(seed)

    def step(self, mean):
        """Input is expected counts per bin, not Hz."""
        mean = np.asarray(mean)
        if mean.shape != self.alpha.shape or not np.isfinite(mean).all() or (mean < 0).any():
            raise ValueError("Expected a finite nonnegative mean per channel")
        use_round = self.rng.random(mean.shape) < self.alpha
        rounded = np.floor(mean + self.rng.random(mean.shape)).astype(np.int64)
        return np.where(use_round, rounded, self.rng.poisson(mean))

"""Optional pulse and sustained button responses on the movement population."""

from dataclasses import dataclass

import numpy as np

from .procedural import button

DT = 0.02
HOLD = np.array([0, 0.16, 0.34, 0.56, 0.84, 1.16, 1.60, 2.20])
PULSE = np.array([0, 0.12, 0.25, 0.38, 0.52, 0.66, 0.82, 0.96, 1.25])


def draw_coefficients(center, root, hz, rng, *, quantile=None, lognorm=None):
    # Sample a channel vector jointly across all event coefficients. Preserve the
    # heavy tail of gesture strength within each quartile of active rest rates.
    ans = np.zeros((center.shape[-1], len(hz)))
    responsive = np.flatnonzero(hz >= 0.5)
    for k, ids in enumerate(np.array_split(responsive[np.argsort(hz[responsive])], 4)):
        if not len(ids):
            continue
        z = rng.normal(size=(len(ids), root.shape[-1])) @ root[k].T
        mag = np.linalg.norm(z, axis=1)
        order = np.argsort(np.argsort(mag))
        if quantile is not None:
            rank = (order + rng.random(len(ids))) / len(ids)
            target = np.interp(rank, np.linspace(0, 1, 17), quantile[k])
        else:
            mu, sigma = lognorm[k]
            scores = np.sort(rng.standard_normal(len(ids)).clip(-2.5, 2.5))
            target = np.exp(mu + sigma * scores[order])
        sample = center[k] + z * (target / np.maximum(mag, 1e-8))[:, None]
        ans[:, ids] = sample.T
    return ans


def _lookup(matrix, knots):
    ts = np.arange(round(knots[-1] / DT)) * DT
    b = np.stack([np.interp(ts, knots, c) for c in np.eye(len(knots))[:-1]], axis=1)
    return b @ matrix


@dataclass(frozen=True)
class ClickSettings:
    """Opt-in gesture response for a reach population.

    A single explicit hold strength scales both components unless a separate
    transient strength is provided. Setting only strength to zero is neutral.
    """

    mode: str = "pulse"
    strength: float | None = None
    transient_strength: float | None = None

    def __post_init__(self):
        if self.mode not in ("pulse", "hold"):
            raise ValueError("Expected click mode 'pulse' or 'hold'")
        if self.mode == "pulse" and self.transient_strength is not None:
            raise ValueError("Only hold allows a separate transient strength")
        for x in (self.strength, self.transient_strength):
            if x is not None and not 0 <= x <= 2:
                raise ValueError("Click strengths must be in [0, 2]")


class ClickOverlay:
    """One gain vector per 20 ms. Cue events are independent of decoded button state."""

    def __init__(self, rest_hz, settings: ClickSettings, *, seed, model=None):
        mode = settings.mode
        strength = settings.strength
        transient_strength = settings.transient_strength
        hz = np.asarray(rest_hz)
        if hz.ndim != 1 or not hz.size or not np.isfinite(hz).all() or (hz < 0).any():
            raise ValueError("Invalid rest rates")
        if strength is None:
            strength = 0.65 if mode == "pulse" else 0.35
            if mode == "hold" and transient_strength is None:
                transient_strength = 0.8
        self.mode = mode
        self.null = np.zeros(len(hz))
        beta = self.coefficients(settings, hz, seed, model)
        if not np.isfinite(beta).all():
            raise ValueError("Corrupt bank")
        if mode == "hold":
            transient_strength = strength if transient_strength is None else transient_strength
            # Interpolate the level change over 0.2 to 1.0 s. Scale the remaining
            # learned transient independently. Equal gains reproduce the raw curve.
            self.hold = beta[0] * strength
            fall = np.clip((1.0 - np.arange(round(HOLD[-1] / DT)) * DT) / 0.8, 0.0, 1.0)[:, None]
            residual = fall * beta[0] * (transient_strength - strength)
            self.press = _lookup(beta[1:8], HOLD) * transient_strength + residual
            self.release = _lookup(beta[8:], HOLD) * transient_strength - residual
        else:
            self.nogo = _lookup(beta[:8], PULSE)
            self.go = self.nogo + _lookup(beta[8:], PULSE)
        self.strength = strength if mode == "pulse" else 1.0
        self.reset()

    @staticmethod
    def coefficients(settings, hz, seed, model):
        mode = settings.mode
        rng = np.random.default_rng([seed, 1603])
        if model is None:
            return button(mode, hz, rng, HOLD if mode == "hold" else PULSE)
        return draw_coefficients(
            model[mode + "_center"], model[mode + "_root"], hz, rng, lognorm=model[mode + "_lognorm"]
        )

    def reset(self):
        self.down = False
        self.age = 0
        self.tail = None
        self.steady = self.null

    def _current(self):
        if self.tail is None or self.age >= len(self.tail):
            return self.steady
        return self.steady + self.tail[self.age]

    def _edge(self, down):
        previous = self._current()
        self.down = down
        self.steady = self.hold if down else self.null
        transient = self.press if down else self.release
        # If a press or release interrupts the preceding transient, retain its
        # instantaneous level and taper the mismatch over 160 ms.
        diff = previous - self.steady - transient[0]
        if np.max(np.abs(diff)) > 1e-6:
            transient = transient.copy()
            transient[:8] += np.linspace(1, 0, 8)[:, None] * diff
        self.tail = transient
        self.age = 0

    def onset(self, go=True):
        if self.down:
            return
        if self.mode == "hold":
            if go:
                self._edge(True)
        else:
            self.tail = self.go if go else self.nogo
            self.down = True
            self.age = 0

    def offset(self):
        if self.mode == "hold" and self.down:
            self._edge(False)
        else:
            self.down = False  # a brief response can outlast the cue

    def step(self):
        z = self._current()
        self.age += 1
        return np.exp(np.clip(z * self.strength, -1.6, 1.6))

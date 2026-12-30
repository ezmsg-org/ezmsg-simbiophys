"""Streaming array-common and electrode-private field potentials in microvolts."""

import numpy as np
from scipy.signal import butter, sosfilt


class ArrayField:
    """Replace the slow part of a 30 kHz noise source with calibrated 2 kHz fields.

    Gains have three rows (filter bands), then one column per array for private
    innovations followed by one per array for common innovations. Each output
    receives an independent private innovation even when a tuning is repeated.
    """

    def __init__(self, gains, arrays, *, seed, output_order=None):
        gains = np.asarray(gains, dtype=float)
        arrays = np.asarray(arrays)
        if (
            gains.ndim != 2
            or gains.shape[0] != 3
            or gains.shape[1] % 2
            or not np.isfinite(gains).all()
            or (gains < 0).any()
        ):
            raise ValueError("Expected finite nonnegative gains of shape (3, 2 * arrays)")
        n = gains.shape[1] // 2
        if (
            arrays.ndim != 1
            or not arrays.size
            or arrays.dtype.kind not in "iu"
            or (arrays < 0).any()
            or (arrays >= n).any()
        ):
            raise ValueError("Expected one valid array index per electrode")
        self.rng = np.random.default_rng(seed)
        self.arrays = arrays
        self.output_order = None
        if output_order is not None:
            order = np.asarray(output_order)
            if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(len(arrays))):
                raise ValueError("Expected a permutation of electrode indices")
            self.output_order = order.astype(np.intp)
        self.sections = [
            butter(3, 28, fs=2000, output="sos"),
            butter(3, [35, 135], btype="bandpass", fs=2000, output="sos"),
            butter(3, [145, 350], btype="bandpass", fs=2000, output="sos"),
        ]
        self.gains = np.column_stack((gains[:, arrays], gains[:, n:]))
        self.state = [np.zeros((len(s), 2, self.gains.shape[1])) for s in self.sections]
        self.last = np.zeros(len(arrays))
        self.high = butter(8, 550, fs=30000, btype="highpass", output="sos")
        self.tail = None
        self.weights = np.arange(1, 16)[None, :, None] / 15

    def highpass(self, x):
        """Filter the existing background sources before spatial mixing."""
        if not len(x):
            return x
        if self.tail is None:
            self.tail = np.zeros((len(self.high), 2, x.shape[1]))
        y, self.tail = sosfilt(self.high, x, axis=0, zi=self.tail)
        return y

    def low(self, rows):
        """Generate a whole number of 2 kHz intervals with continuous interpolation."""
        if rows < 0 or rows % 15:
            raise ValueError("Expected whole 2 kHz intervals at 30 kHz")
        n = rows // 15
        if not n:
            return np.empty((0, len(self.arrays)))
        innovations = self.rng.standard_normal((n, *self.gains.shape))
        y = np.zeros((n, self.gains.shape[1]))
        for i, sos in enumerate(self.sections):
            part, self.state[i] = sosfilt(sos, innovations[:, i], axis=0, zi=self.state[i])
            y += part * self.gains[i]
        width = len(self.arrays)
        private = y[:, :width]
        private += y[:, width + self.arrays]
        points = np.vstack((self.last, private))
        self.last = points[-1].copy()
        # Reorder 2 kHz samples once. Gathering and scattering the full
        # 30 kHz matrix after interpolation is expensive on wide streams.
        if self.output_order is not None:
            points = np.take(points, self.output_order, axis=1)
        interpolated = self.weights * np.diff(points, axis=0)[:, None, :]
        interpolated += points[:-1, None, :]
        return interpolated.reshape(rows, width)

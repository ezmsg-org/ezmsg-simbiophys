"""Velocity binning, population counts and spike event placement."""

import ezmsg.core as ez
import numpy as np
import sparse
from ezmsg.baseproc import BaseStatefulTransformer, BaseTransformerUnit, processor_state
from ezmsg.sigproc.util.segment import ConfigChain
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

from .population import DT as BIN
from .population import PopulationEncoder, SyntheticParticipant


def _check(msg, width=2):
    if list(msg.dims) != ["time", "ch"] or msg.data.ndim != 2 or msg.data.shape[1] != width:
        raise ValueError(f"Expected (time, ch) with {width} channels")
    dt = msg.axes["time"].gain
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(msg.data).all():
        raise ValueError("Expected finite values and a positive sample interval")
    return dt


def with_preview(message: AxisArray, future_mps: np.ndarray) -> AxisArray:
    """Attach 18 known bins after the message. Input and future are 20 ms averages in m/s."""
    if not np.isclose(_check(message), BIN, rtol=1e-7, atol=1e-12):
        raise ValueError("Preview requires 20 ms bins")
    future = np.asarray(future_mps, dtype=float)
    if future.shape != (18, 2) or not np.isfinite(future).all():
        raise ValueError("Provide 18 finite future velocity pairs in m/s")
    return replace(message, attrs={**message.attrs, "preview_mps": future.tolist()})


class VelocityBinsSettings(ez.Settings):
    meters_per_unit: float = 1.0


@processor_state
class VelocityBinsState:
    pending: np.ndarray | None = None
    configs: ConfigChain | None = None


class VelocityBinsTransformer(BaseStatefulTransformer[VelocityBinsSettings, AxisArray, AxisArray, VelocityBinsState]):
    """Integrate equal-duration Cartesian velocities over full 20 ms bins only."""

    def _reset_state(self, message):
        self.state.pending = np.empty((0, 2), dtype=np.float64)
        self.state.configs = ConfigChain("velocity_mps", BIN)

    def _process(self, message):
        dt = _check(message)
        n = round(BIN / dt)
        if n < 1 or not np.isclose(n * dt, BIN, rtol=1e-7, atol=1e-12):
            raise ValueError("Input sample period must divide 20 ms exactly")
        if "preview_mps" in message.attrs and n != 1:
            raise ValueError("Preview requires pre-binned 20 ms input")
        scale = self.settings.meters_per_unit
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("meters_per_unit must be positive and finite")
        past = self.state.pending
        data = np.concatenate([past, message.data], axis=0)
        end = len(data) // n * n
        self.state.pending = data[end:].copy()
        vel = data[:end].reshape(-1, n, 2).mean(1) * scale
        axis = message.axes["time"]
        return replace(
            message,
            data=vel,
            axes={**message.axes, "time": replace(axis, gain=BIN, offset=axis.offset - len(past) * dt)},
            attrs={**message.attrs, "unit": "m/s"},
            config_id=self.state.configs.update(message.config_id),
        )


class VelocityBinsUnit(BaseTransformerUnit[VelocityBinsSettings, AxisArray, AxisArray, VelocityBinsTransformer]):
    SETTINGS = VelocityBinsSettings


class PopulationCountsSettings(ez.Settings):
    model_file: str | None = None
    output_ch: int = 192
    participant_seed: int = 42
    seed: int = 6767


@processor_state
class PopulationCountsState:
    encoder: PopulationEncoder | None = None
    axis: AxisArray.CoordinateAxis | None = None
    configs: ConfigChain | None = None


class PopulationCountsTransformer(
    BaseStatefulTransformer[PopulationCountsSettings, AxisArray, AxisArray, PopulationCountsState]
):
    """Generate counts from Cartesian velocity. Look ahead only on explicit preview."""

    def _reset_state(self, message):
        cfg = self.settings
        person = SyntheticParticipant(seed=cfg.participant_seed, channels=cfg.output_ch, model=cfg.model_file)
        s = self.state
        s.encoder = person.encoder(seed=cfg.seed)
        n = s.encoder.n_channels
        s.axis = AxisArray.CoordinateAxis(data=np.array([f"ch{i}" for i in range(n)]), dims=["ch"])
        s.axis.fingerprint
        s.configs = ConfigChain("population_counts", s.encoder.pin, s.encoder.qc)

    def _process(self, message):
        if not np.isclose(_check(message), BIN, rtol=1e-7, atol=1e-12):
            raise ValueError("PopulationCounts requires 20 ms velocity bins")
        attrs = dict(message.attrs)
        timeline = None
        if "preview_mps" in attrs:
            preview = np.asarray(attrs.pop("preview_mps"), dtype=float)
            if preview.shape != (18, 2) or not np.isfinite(preview).all():
                raise ValueError("Expected 18 finite future XY velocity pairs")
            timeline = np.concatenate((message.data, preview))
        enc = self.state.encoder
        counts = np.empty((len(message.data), enc.n_channels), dtype=np.int64)
        for i, velocity in enumerate(message.data):
            future = None if timeline is None else timeline[i + 1 : i + 19]
            counts[i] = enc.step(velocity, preview=future)
        return replace(
            message,
            data=counts,
            axes={**message.axes, "ch": self.state.axis},
            attrs={**attrs, "unit": "count", "preview_bins": 18 if timeline is not None else 0},
            config_id=self.state.configs.update(message.config_id),
        )


class PopulationCountsUnit(
    BaseTransformerUnit[PopulationCountsSettings, AxisArray, AxisArray, PopulationCountsTransformer]
):
    SETTINGS = PopulationCountsSettings


class CountEventsSettings(ez.Settings):
    output_fs: float = 30000.0
    seed: int = 6768
    min_interval: float = 0.0
    """Minimum seconds between events on the same channel. Zero retains the original placement."""


def _gap(settings, dt):
    interval = settings.min_interval
    fs = settings.output_fs
    if not np.isfinite(interval) or interval < 0 or interval > dt or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a positive output rate and a minimum interval within one bin")
    return max(1, int(np.ceil(interval * fs - 1e-10)))


@processor_state
class CountEventsState:
    first: np.ndarray | None = None
    spacing: np.random.Generator | None = None
    rng: np.random.Generator | None = None
    configs: ConfigChain | None = None


class CountEventsTransformer(BaseStatefulTransformer[CountEventsSettings, AxisArray, AxisArray, CountEventsState]):
    """Scatter each channel's sampled count into distinct timestamps inside the bin."""

    def _reset_state(self, message):
        self.state.rng = np.random.default_rng(self.settings.seed)
        self.state.configs = ConfigChain("count_events", self.settings.output_fs, self.settings.min_interval)
        self.state.first = np.zeros(message.data.shape[1], dtype=int)
        self.state.spacing = self.state.rng.spawn(1)[0]

    def _space(self, ch, offsets, n, gap):
        """Redraw only affected channels, carrying the last event across time bins."""
        first = self.state.first
        # ch is grouped by construction. The order within a channel is immaterial.
        t = np.sort(ch * n + offsets) % n
        hit = t < first[ch]
        hit[1:] |= (ch[1:] == ch[:-1]) & (np.diff(t) < gap)
        for c in np.unique(ch[hit]):
            start, end = np.searchsorted(ch, [c, c + 1])
            count = end - start
            # Uniform combinations on a shorter timeline, then insert gap-1
            # blank samples between neighbours. A separate RNG leaves future
            # unconstrained placements and count draws unchanged.
            available = n - first[c] - (gap - 1) * (count - 1)
            draws = self.state.spacing.choice(available, count, replace=False)
            t[start:end] = first[c] + np.sort(draws) + (gap - 1) * np.arange(count)
        first.fill(0)
        np.maximum.at(first, ch, t + gap - n)
        return t

    def _process(self, message):
        counts = message.data
        if counts.ndim != 2:
            raise ValueError("Expected a matrix of counts")
        ratio = _check(message, counts.shape[1]) * self.settings.output_fs
        if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=1e-7):
            raise ValueError("Output rate must yield a whole number of samples per bin")
        n = round(ratio)
        if counts.dtype.kind not in "iu" or np.any(counts < 0) or np.any(counts > n):
            raise ValueError("Counts must be integers between zero and the number of output samples per bin")
        gap = _gap(self.settings, message.axes["time"].gain)
        if gap > 1 and np.any(counts > n // gap):
            raise ValueError("Explicit counts exceed the sustainable capacity of the minimum event interval")
        ts = []
        chs = []
        for i, row in enumerate(counts):
            # Independent event RNG. Resolve same-channel ties by redrawing collisions.
            ch = np.repeat(np.arange(len(row)), row.astype(np.int64))
            offsets = self.state.rng.integers(n, size=len(ch))
            while True:
                _, first = np.unique(ch * n + offsets, return_index=True)
                if len(first) == len(ch):
                    break
                mask = np.ones(len(ch), bool)
                mask[first] = False
                offsets[mask] = self.state.rng.integers(n, size=mask.sum())
            if gap > 1:
                offsets = self._space(ch, offsets, n, gap)
            ts.append(i * n + offsets)
            chs.append(ch)
        coords = np.stack([np.concatenate(v) for v in (ts, chs)]) if ts else np.zeros((2, 0), dtype=np.int64)
        events = sparse.COO(coords, np.ones(coords.shape[1], dtype=np.int8), shape=(len(counts) * n, counts.shape[1]))
        return replace(
            message,
            data=events,
            axes={**message.axes, "time": replace(message.axes["time"], gain=1 / self.settings.output_fs)},
            attrs={**message.attrs, "unit": "event"},
            config_id=self.state.configs.update(message.config_id),
        )


class CountEventsUnit(BaseTransformerUnit[CountEventsSettings, AxisArray, AxisArray, CountEventsTransformer]):
    SETTINGS = CountEventsSettings


class RateEventsSettings(CountEventsSettings):
    alpha: tuple[float, ...] = ()


@processor_state
class RateEventsState:
    clipped_events: int = 0
    sampler: object | None = None
    scatter: CountEventsTransformer | None = None


class RateEventsTransformer(BaseStatefulTransformer[RateEventsSettings, AxisArray, AxisArray, RateEventsState]):
    """Convert conditional Hz to mixed counts once, then place those events in time."""

    def _reset_state(self, message):
        from .population_dynamics import CountSampler

        draw, place = np.random.SeedSequence(self.settings.seed).spawn(2)
        self.state.sampler = CountSampler(self.settings.alpha, seed=draw)
        self.state.scatter = CountEventsTransformer(
            CountEventsSettings(
                output_fs=self.settings.output_fs,
                seed=int(place.generate_state(1)[0]),
                min_interval=self.settings.min_interval,
            )
        )

    def _process(self, message):
        dt = _check(message, len(self.settings.alpha))
        counts = np.empty(message.data.shape, dtype=np.int64)
        for i, row in enumerate(message.data):
            counts[i] = self.state.sampler.step(row * dt)
        gap = _gap(self.settings, dt)
        if gap > 1:
            # Bound only sampled events. The sustainable capacity works even
            # when the previous bin emitted an event in its last sample.
            capacity = round(dt * self.settings.output_fs) // gap
            excess = int(np.maximum(counts - capacity, 0).sum())
            if excess and not self.state.clipped_events:
                ez.logger.warning(
                    "Sampled spikes exceeded the minimum interval capacity (%d per bin). Extra events are clipped.",
                    capacity,
                )
            self.state.clipped_events += excess
            np.minimum(counts, capacity, out=counts)
        return self.state.scatter(replace(message, data=counts))

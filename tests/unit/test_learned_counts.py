import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.simbiophys.learned_counts import (
    CountEventsSettings,
    CountEventsTransformer,
    PopulationCountsSettings,
    PopulationCountsTransformer,
    VelocityBinsSettings,
    VelocityBinsTransformer,
    with_preview,
)


def msg(x, offset=0.0, dt=0.02, segment=0):
    return AxisArray(
        x,
        dims=["time", "ch"],
        stream_dim="time",
        axes={"time": AxisArray.TimeAxis(fs=1 / dt, offset=offset)},
        key="cursor",
        segment=segment,
        config_id=136,
    )


def test_exact_event_counts_and_invalid_inputs():
    tr = CountEventsTransformer(CountEventsSettings(output_fs=300))
    d = tr(msg(np.array([[6, 2], [3, 0]], dtype=np.int32))).data.todense()
    np.testing.assert_array_equal(d.reshape(2, 6, 2).sum(1), [[6, 2], [3, 0]])
    for value in (7, -1, 0.5):
        with pytest.raises(ValueError):
            tr(msg(np.array([[value, 0]])))


def test_spacing_counts_across_bins_and_segments():
    settings = CountEventsSettings(min_interval=0.001)
    x = np.array([[20, 2], [20, 19], [0, 0], [17, 14], [20, 20]])
    p = CountEventsTransformer(settings)
    expected = p(msg(x, dt=0.02)).data.todense()
    np.testing.assert_array_equal(expected.reshape(-1, 600, 2).sum(1), x)
    for column in expected.T:
        assert np.min(np.diff(np.flatnonzero(column))) >= 30
    split = CountEventsTransformer(settings)
    chunks = [split(msg(x[a:b], dt=0.02, offset=a * 0.02)).data.todense() for a, b in [(0, 1), (1, 1), (1, 4), (4, 5)]]
    np.testing.assert_array_equal(np.vstack(chunks), expected)
    np.testing.assert_array_equal(p(msg(x, dt=0.02, segment=1)).data.todense(), expected)
    with pytest.raises(ValueError, match="capacity"):
        p(msg(np.array([[21, 0]]), dt=0.02))
    for value in [-1, np.inf, np.nan, 0.021]:
        with pytest.raises(ValueError, match="interval"):
            CountEventsTransformer(CountEventsSettings(min_interval=value))(msg(x, dt=0.02))


def test_spacing_clips_only_sampled_excess():
    from ezmsg.simbiophys.learned_counts import RateEventsSettings, RateEventsTransformer

    rate = msg(np.array([[1300.0, 100.0], [1050.0, 0.0]]), dt=0.02)
    for interval, expected, clipped in [(0.0, [[26, 2], [21, 0]], 0), (0.001, [[20, 2], [20, 0]], 7)]:
        p = RateEventsTransformer(RateEventsSettings(alpha=(1.0, 1.0), min_interval=interval))
        y = p(rate).data.todense()
        np.testing.assert_array_equal(y.reshape(2, 600, 2).sum(1), expected)
        assert p.state.clipped_events == clipped


def test_split_stream_preserves_timing_and_samples(tmp_path):
    x = np.random.default_rng(29).normal(size=(37, 2)) * 100

    def run(boundaries):
        bins = VelocityBinsTransformer(VelocityBinsSettings(meters_per_unit=0.001))
        draw = PopulationCountsTransformer(PopulationCountsSettings(output_ch=8, seed=19))
        events = CountEventsTransformer(CountEventsSettings(output_fs=3000, seed=20))
        a = []
        b = []
        c = []
        emitted = 0
        for start, stop in zip(boundaries, boundaries[1:]):
            vel = bins(msg(x[start:stop], 0.005 * start + 1.0, 0.005))
            counts = draw(vel)
            spikes = events(counts)
            assert counts.key == "cursor" and counts.attrs["unit"] == "count"
            assert len(counts.axes["ch"].data) == 8
            assert spikes.axes["time"].offset == pytest.approx(1.0 + 0.02 * emitted)
            assert spikes.axes["time"].gain == pytest.approx(1 / 3000)
            a.append(vel.data)
            b.append(counts.data)
            c.append(spikes.data.todense())
            emitted += len(counts.data)
        return tuple(np.concatenate(t) for t in (a, b, c))

    v, y, z = run([0, len(x)])
    np.testing.assert_allclose(v, x[:36].reshape(9, 4, 2).mean(1) * 0.001)
    assert z.max() == 1
    np.testing.assert_array_equal(y, z.reshape(9, 60, 8).sum(1))
    for expected, actual in zip((v, y, z), run([0, 1, 1, 2, 11, 12, 25, 37])):
        np.testing.assert_array_equal(expected, actual)


def test_segment_discards_incomplete_velocity_and_model_history(tmp_path):
    bins = VelocityBinsTransformer(VelocityBinsSettings())
    assert len(bins(msg(np.ones((2, 2)), dt=0.005)).data) == 0
    v = bins(msg(np.zeros((4, 2)), offset=10.0, dt=0.005, segment=1))
    assert not v.data.any() and v.axes["time"].offset == 10.0
    enc = PopulationCountsTransformer(PopulationCountsSettings(output_ch=8))
    enc(msg(np.ones((8, 2))))
    enc(v)
    assert not enc.state.encoder.history.any()


def test_preview_clock_validation_and_alignment():
    settings = PopulationCountsSettings(output_ch=8, seed=202)
    v = np.random.default_rng(1).normal(scale=0.15, size=(48, 2))

    def run(bounds):
        draw = PopulationCountsTransformer(settings)
        chunks = []
        for a, b in zip(bounds, bounds[1:]):
            x = draw(with_preview(msg(v[a:b], offset=0.02 * a), v[b : b + 18]))
            assert "preview_mps" not in x.attrs and x.attrs["preview_bins"] == 18
            chunks.append(x.data)
        return np.concatenate(chunks)

    np.testing.assert_array_equal(run([0, 30]), run([0, 9, 13, 30]))
    with pytest.raises(ValueError, match="18"):
        with_preview(msg(v), v[:3])
    with pytest.raises(ValueError, match="20 ms"):
        PopulationCountsTransformer(settings)(msg(v, dt=0.06))
    with pytest.raises(ValueError, match="divide"):
        VelocityBinsTransformer(VelocityBinsSettings())(msg(v, dt=0.003))

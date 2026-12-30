import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.simbiophys.learned_counts import RateEventsSettings, RateEventsTransformer
from ezmsg.simbiophys.population_dynamics import CountSampler, PopulationDynamics


def test_stationary_correlations_and_bias():
    p = PopulationDynamics([[0.35], [0.35]], [0.7], [0.1, 0.1], [0.5, 0.5], seed=123)
    x = np.array([p.step(1.3) for _ in range(20000)])
    np.testing.assert_allclose(x.mean(0), 1.0, atol=0.04)
    log = np.log(x)
    np.testing.assert_allclose(np.cov(log.T)[0, 1], (0.35 * 1.3) ** 2, atol=0.02)
    np.testing.assert_allclose(np.cov(log[:-1, 0], log[1:, 0])[0, 1], 0.7 * (0.35 * 1.3) ** 2 + 0.05, atol=0.02)
    with pytest.raises(ValueError):
        PopulationDynamics([[0]], [1], [0], [0.1])


def test_rate_to_events_conserves_mixed_counts_and_chunking():
    settings = RateEventsSettings(output_fs=1000, seed=11, alpha=(1.0, 0.0, 0.6))
    a, b = RateEventsTransformer(settings), RateEventsTransformer(settings)

    def events(proc, n):
        x = AxisArray(
            data=np.tile([100.0, 50.0, 15.0], (n, 1)), dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=50)}
        )
        return proc(x).data.todense()

    result = events(a, 100)
    np.testing.assert_array_equal(result, np.vstack([events(b, 19), events(b, 81)]))
    counts = result.reshape(100, 20, 3).sum(1)
    assert np.all(counts[:, 0] == 2)
    sampler = CountSampler(settings.alpha, seed=np.random.SeedSequence(11).spawn(2)[0])
    np.testing.assert_array_equal(counts, [sampler.step([2.0, 1.0, 0.3]) for _ in range(100)])

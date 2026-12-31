import ezmsg.core as ez
import numpy as np
import pytest
from ezmsg.util.messagecodec import message_log
from ezmsg.util.messagelogger import MessageLoggerSettings
from ezmsg.util.terminate import TerminateOnTotalSettings

from ezmsg.simbiophys.system.population_velocity import PopulationVelocityEncoder, PopulationVelocitySettings
from tests.integration.test_velocity_encoder_unit import EncoderUnitTest, EncoderUnitTestSettings


class PopulationRun(EncoderUnitTest):
    ENCODER = PopulationVelocityEncoder()


@pytest.mark.parametrize("fs,field", [(3000.0, False), (30000.0, True)])
def test_population_ecephys(tmp_path, fs, field):
    path = tmp_path / "log.jsonl"
    settings = EncoderUnitTestSettings(
        encoder_settings=PopulationVelocitySettings(
            output_ch=8, meters_per_unit=0.001, output_fs=fs, field=field, n_sources=3
        ),
        log_settings=MessageLoggerSettings(output=path),
        term_settings=TerminateOnTotalSettings(total=12),
    )
    system = PopulationRun(settings)
    assert isinstance(system.ENCODER, PopulationVelocityEncoder)
    ez.run(SYSTEM=system)
    messages = [m for m in message_log(path) if len(m.data)]
    assert len(messages) >= 2
    np.testing.assert_allclose(np.diff([m.axes["time"].offset for m in messages]), 0.02, atol=1e-6)
    for m in messages:
        assert m.data.shape == (int(fs * 0.02), 8) and np.isfinite(m.data).all()
        assert m.attrs["unit"] == "microvolts"
        assert np.isclose(m.axes["time"].gain, 1 / fs)

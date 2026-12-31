"""Cartesian velocity to population spike counts and optional synthetic ecephys."""

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import BaseStatefulTransformer, BaseTransformerUnit, processor_state
from ezmsg.event.kernel import ArrayKernel, MultiKernel
from ezmsg.event.kernel_insert import SparseKernelInserterSettings, SparseKernelInserterUnit
from ezmsg.sigproc.coordinatespaces import CoordinateMode, CoordinateSpaces, CoordinateSpacesSettings
from ezmsg.sigproc.math.add import Add
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

from ..array_field import ArrayField
from ..dnss.wfs import WF_UNIT, wf_orig
from ..learned_counts import (
    CountEventsSettings,
    CountEventsUnit,
    PopulationCountsSettings,
    PopulationCountsUnit,
    VelocityBinsSettings,
    VelocityBinsUnit,
)
from ..line_noise import LineNoiseSettings, LineNoiseUnit
from ..population import SyntheticParticipant
from ._signal_unit import SignalUnit, SignalUnitSettings
from .velocity2lfp import Velocity2LFP, Velocity2LFPSettings


class PopulationVelocitySettings(ez.Settings):
    """All velocities are converted to m/s before they reach either branch."""

    model_file: str | None = None
    output_ch: int = 192
    participant_seed: int = 42
    field: bool = False
    meters_per_unit: float = 1.0
    output_fs: float = 30000.0
    max_velocity: float = 0.315
    """Speed in m/s at full LFP modulation."""
    n_sources: int = 8
    drift_scale: float = 4.0
    line_noise_freq: float | None = None
    line_noise_amp: float = 10.0
    seed: int = 6767


@processor_state
class _FieldState:
    field: ArrayField | None = None


class _FieldTransformer(BaseStatefulTransformer[PopulationVelocitySettings, AxisArray, AxisArray, _FieldState]):
    def _reset_state(self, message):
        cfg = self.settings
        if cfg.field:
            person = SyntheticParticipant(seed=cfg.participant_seed, channels=cfg.output_ch, model=cfg.model_file)
            with np.load(person.field_profile(), allow_pickle=False) as f:
                self.state.field = ArrayField(f["gains"], f["array"], seed=cfg.seed + 4)
        else:
            self.state.field = None

    def _process(self, message):
        field = self.state.field
        if field is None:
            return message
        return replace(message, data=field.highpass(message.data) + field.low(len(message.data)))


class _FieldUnit(BaseTransformerUnit[PopulationVelocitySettings, AxisArray, AxisArray, _FieldTransformer]):
    SETTINGS = PopulationVelocitySettings


class PopulationVelocityEncoder(ez.Collection):
    """Procedural or fitted population dynamics with the existing waveform and colored LFP synthesis."""

    SETTINGS = PopulationVelocitySettings
    INPUT_SIGNAL = ez.InputTopic(AxisArray)
    BINS = VelocityBinsUnit()
    COUNTS = PopulationCountsUnit()
    EVENTS = CountEventsUnit()
    WAVEFORMS = SparseKernelInserterUnit()
    UNIT = SignalUnit()
    COORDS = CoordinateSpaces()
    LFP = Velocity2LFP()
    FIELD = _FieldUnit()
    ADD = Add()
    LINE_NOISE = LineNoiseUnit()
    OUTPUT_COUNTS = ez.OutputTopic(AxisArray)
    OUTPUT_SIGNAL = ez.OutputTopic(AxisArray)

    def configure(self):
        s = self.SETTINGS
        n = s.output_ch
        if s.field and s.output_fs != 30000:
            raise ValueError("Array fields require 30 kHz output")
        self.FIELD.apply_settings(s)
        self.BINS.apply_settings(VelocityBinsSettings(meters_per_unit=s.meters_per_unit))
        self.COUNTS.apply_settings(
            PopulationCountsSettings(
                model_file=s.model_file, seed=s.seed, participant_seed=s.participant_seed, output_ch=n
            )
        )
        self.EVENTS.apply_settings(CountEventsSettings(output_fs=s.output_fs, seed=s.seed + 1))
        self.WAVEFORMS.apply_settings(
            SparseKernelInserterSettings(
                kernel=MultiKernel({i + 1: ArrayKernel(wf.astype(np.float32)) for i, wf in enumerate(wf_orig)})
            )
        )
        self.UNIT.apply_settings(SignalUnitSettings(unit=WF_UNIT))
        self.COORDS.apply_settings(CoordinateSpacesSettings(mode=CoordinateMode.CART2POL, axis="ch"))
        self.LFP.apply_settings(
            Velocity2LFPSettings(
                output_fs=s.output_fs,
                output_ch=n,
                n_lfp_sources=s.n_sources,
                max_velocity=s.max_velocity,
                drift_scale=s.drift_scale,
                seed=s.seed + 2,
            )
        )
        self.LINE_NOISE.apply_settings(LineNoiseSettings(freq=s.line_noise_freq, amp=s.line_noise_amp, seed=s.seed + 3))

    def network(self):
        return (
            (self.INPUT_SIGNAL, self.BINS.INPUT_SIGNAL),
            (self.BINS.OUTPUT_SIGNAL, self.COUNTS.INPUT_SIGNAL),
            (self.COUNTS.OUTPUT_SIGNAL, self.OUTPUT_COUNTS),
            (self.COUNTS.OUTPUT_SIGNAL, self.EVENTS.INPUT_SIGNAL),
            (self.EVENTS.OUTPUT_SIGNAL, self.WAVEFORMS.INPUT_SIGNAL),
            (self.WAVEFORMS.OUTPUT_SIGNAL, self.UNIT.INPUT_SIGNAL),
            (self.UNIT.OUTPUT_SIGNAL, self.ADD.INPUT_SIGNAL_A),
            (self.BINS.OUTPUT_SIGNAL, self.COORDS.INPUT_SIGNAL),
            (self.COORDS.OUTPUT_SIGNAL, self.LFP.INPUT_SIGNAL),
            (self.LFP.OUTPUT_SIGNAL, self.FIELD.INPUT_SIGNAL),
            (self.FIELD.OUTPUT_SIGNAL, self.ADD.INPUT_SIGNAL_B),
            (self.ADD.OUTPUT_SIGNAL, self.LINE_NOISE.INPUT_SIGNAL),
            (self.LINE_NOISE.OUTPUT_SIGNAL, self.OUTPUT_SIGNAL),
        )

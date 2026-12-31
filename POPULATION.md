# Population simulation

Generate a reproducible participant and stream spike counts in 20 ms bins.
The default uses randomized preferred directions, speed tuning, cue responses
and a minimum-jerk reach planner. These illustrative parameters let you test a
pipeline without model files. They have no measured fidelity guarantee.
The package includes no fitted population archive and downloads nothing.

## Run a reach

```python
import numpy as np
from ezmsg.simbiophys.population import SyntheticParticipant, ClickSettings

person = SyntheticParticipant(seed=42, channels=192, silent_fraction=0.1)
encoder = person.encoder(seed=17, click=ClickSettings("hold"))
plan = encoder.start_reach(person.planner(seed=3), delay_bins=10, delta=[0.08, 0])
before = np.stack([encoder.step() for _ in range(40)])
encoder.click.onset(go=True)
during = np.stack([encoder.step() for _ in range(25)])
encoder.click.offset()
after = np.stack([encoder.step() for _ in range(50)])
```

The cue precedes go by 200 ms in this example. Displacements are in metres.
Use `ClickSettings("pulse")` for a brief response and `onset(go=False)` for
a no-go cue. Omit `click` to disable button modulation. Applications map their
own task events to these calls. The gain modifies the channel rates before a
single count draw. Both modes use shared population fluctuations and private
channel dynamics.

Keep the participant seed, settings and package version fixed to retain the
same channel tuning. The encoder seed controls stochastic activity and the
planner seed controls movement sampling. Set `channels` to any integer of at
least two. The channels are split into two groups. `modulation` (0 to 1.25)
scales movement and preparation, and `silent_fraction` overrides the
proportion of nearly silent channels.

## Drive the encoder with velocity

```python
live = person.encoder(seed=18)
counts = live.step([0.10, -0.03])
known_future = np.zeros((18, 2))
rates = live.step([0.08, 0.01], preview=known_future, output="hz")
```

Each call advances the clock once. The default returns integer counts.
`output="mean"` gives expected counts before stochastic fluctuations and
`output="hz"` gives conditional rates including those fluctuations. Velocity
is the average Cartesian XY velocity in m/s over the current bin. An optional
preview contains the **next** 18 bins (360 ms). Without it, the encoder holds
the current input for unknown future samples and never waits for another bin.
Procedural movement tuning uses only current velocity. The fitted network
uses 11 taps from −240 to +360 ms with 60 ms spacing.

Use one trajectory source at a time. With a scheduled plan call `step()` and
let the encoder obtain its own preview. Call `cancel()` before switching to
live input. This clears the cue and plan while preserving recent velocity
and noise state. For a shared `ezmsg.kinematics` reach schedule use
`step_scheduled(schedule, at)` on consecutive 20 ms ticks from a fresh encoder.

## Supply a population model

Pass `model=path` to `SyntheticParticipant` for a local version 1 population
NPZ. The loader checks numeric shapes and finite values with pickling disabled.
An explicit missing or invalid model raises an error when first used.
The schema in `population/profiles.py` covers the velocity network, movement
flow, calibration probes, channel statistics for two electrode groups, shared
noise, fields and both gesture modes. The participant draw combines a mean
and three shared factors before sampling individual channels.

For a fitted participant, `person.export(new_directory)` writes sampled
neural, movement and field profiles and returns the neural profile path.
Pass that path to `PopulationEncoder` to load one sampled neural profile.
Keep the original population archive and seed to reproduce the optional
gesture coefficients. Recreate procedural participants directly from settings.

## Connect an ezmsg graph

```python
from ezmsg.simbiophys.system.population_velocity import (
    PopulationVelocityEncoder, PopulationVelocitySettings,
)

graph = PopulationVelocityEncoder(PopulationVelocitySettings(
    output_ch=64, participant_seed=42, field=True, output_fs=30000,
))
```

Send XY velocity as an AxisArray with dimensions `["time", "ch"]` to
`INPUT_SIGNAL`. The input sample period must divide 20 ms exactly. Set
`meters_per_unit=0.001` for mm/s. The graph averages complete bins and
carries partial bins across chunks within a segment. It publishes
`OUTPUT_COUNTS` and broadband `OUTPUT_SIGNAL`. The optional array field
requires 30 kHz output. Set `model_file` for a fitted population.
For counts alone, connect `PopulationCountsUnit` from `learned_counts` to
20 ms velocity in m/s. Use `with_preview(message, future_mps)` on pre-binned
input for explicit lookahead. The 18 rows follow the last row of the chunk.
Without this attribute, chunk size has no effect on available future input.

## Migration

The experimental 60 ms `CountModel`, `LearnedCountsUnit` and
`LearnedVelocityEncoder` have been removed. Use `SyntheticParticipant`,
`simbiophys.PopulationCountsUnit` and `simbiophys.PopulationVelocityEncoder`
respectively. Update bin durations and preview sizes when migrating a graph.
The old fitted archives are incompatible. The separate cosine-based
`VelocityEncoder` and event placement utilities remain available.

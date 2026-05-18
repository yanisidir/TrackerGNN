# TrackML Data Format

TrackerGNN starts from the TrackML event CSV files. Each event is represented by
several tables with a shared event prefix, for example:

```text
data/raw/event000001000-hits.csv
data/raw/event000001000-particles.csv
data/raw/event000001000-truth.csv
data/raw/event000001000-cells.csv
```

The initial project scope is limited to loading and inspecting these files.
Graph construction is intentionally left for a later stage.

## Hits

The hits table contains reconstructed detector hit positions. Each row
corresponds to one spatial hit in the tracker, with identifiers for the detector
volume, layer, and module where the hit was recorded.

Important columns usually include:

- `hit_id`: unique hit identifier within the event
- `x`, `y`, `z`: hit position in detector coordinates
- `volume_id`, `layer_id`, `module_id`: detector location identifiers

Hits will later become the natural node candidates for tracking graphs.

## Particles

The particles table contains simulated charged particles associated with the
event. It describes the generated particle kinematics and production point.

Important columns usually include:

- `particle_id`: unique simulated particle identifier
- `vx`, `vy`, `vz`: production vertex coordinates
- `px`, `py`, `pz`: particle momentum components
- `q`: particle charge
- `nhits`: number of associated hits

This table is useful for physics studies, truth-level selections, and
performance breakdowns versus particle momentum or detector region.

## Truth

The truth table links detector hits to simulated particles. Each row connects a
`hit_id` to the `particle_id` that produced the hit, along with truth-level
metadata such as the particle contribution to the measured hit.

Important columns usually include:

- `hit_id`: detector hit identifier
- `particle_id`: simulated particle responsible for the hit
- `tx`, `ty`, `tz`: true intersection position
- `tpx`, `tpy`, `tpz`: true particle momentum at the hit
- `weight`: contribution or importance weight for the hit-particle assignment

This table provides the supervision needed for later edge labels and tracking
evaluation.

## Cells

The cells table contains lower-level detector readout information associated
with hits. A single reconstructed hit can be built from multiple activated
sensor cells.

Important columns usually include:

- `hit_id`: reconstructed hit associated with the sensor cell
- `ch0`, `ch1`: local sensor channel coordinates
- `value`: cell signal value

Cell information can support more detailed detector studies, but the first
TrackerGNN workflows will focus on hit, particle, and truth tables.

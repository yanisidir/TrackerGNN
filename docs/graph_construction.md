# Sparse TrackML Graph Construction

TrackerGNN's first graph-building step converts one TrackML event into a sparse
PyTorch Geometric graph for edge classification. This is a preprocessing graph,
not a trained tracker.

## Inputs

The graph builder loads a full TrackML event with `load_event(event_prefix)`.
The expected files are:

```text
event000001080-hits.csv
event000001080-particles.csv
event000001080-truth.csv
event000001080-cells.csv
```

The default script target is:

```text
data/raw/train_100_events/event000001080
```

and the default output is:

```text
data/processed/trackml_graph_event000001080.pt
```

## Hit Selection

To keep the first graph manageable, the builder filters the event before making
edges:

- Join `hits.csv` to `truth.csv` using `hit_id`.
- Count truth-linked hits for each nonzero `particle_id`.
- Keep hits belonging to particles with at least `--min-particle-hits` hits.
- Drop noise hits with `particle_id == 0` by default.
- Add noise hits only when `--include-noise` is passed.
- Sort selected hits by radius and cap the graph with `--max-hits`.

The default selection options are:

```text
--max-hits 5000
--min-particle-hits 6
```

## Node Features

Each selected hit becomes one graph node. The first node feature vector is:

```text
x, y, z, r, phi
```

where:

- `r = sqrt(x^2 + y^2)`
- `phi = atan2(y, x)`

The coordinates `x`, `y`, `z`, and `r` are divided by `1000` for a rough
detector-scale normalization. `phi` is left unchanged.

## Sparse Edge Candidates

Edges are directed outward in detector radius:

1. Sort hits by radius `r`.
2. For each hit, consider only hits at larger radius.
3. Apply geometric compatibility cuts:
   - `--max-dr 200`
   - `--max-dphi 0.2`
   - `--max-dz 300`
4. Keep at most `--max-neighbors 16` outgoing candidates per hit.

The `dphi` cut uses wrapped azimuthal distance, so candidates are compared
correctly across the `-pi` to `pi` boundary.

## Edge Labels

Each candidate edge receives a binary label:

```text
edge_y = 1  if both hits have the same nonzero particle_id
edge_y = 0  otherwise
```

Noise-to-noise edges are therefore negative, even if both hits have
`particle_id == 0`.

## Output Object

The saved PyTorch Geometric `Data` object contains:

```text
x            normalized node features
edge_index   directed candidate edges
edge_y       binary edge labels
hit_id       original TrackML hit identifiers
particle_id  truth particle identifier for each node
```

This object is ready for future edge-classification model development. GNN
training is intentionally not implemented in this step.

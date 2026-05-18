# Current Results

This page records the current TrackerGNN results on the first sparse TrackML
event graph. The numbers are early development benchmarks, not final tracking
performance.

## Event and Graph

- Event: `event000001080`
- Nodes: 5000
- Edges: 73623
- Positive edges: 765
- Positive edge fraction: 1.04%

The graph construction creates a highly imbalanced edge-classification problem:
only about one edge in one hundred is a true same-particle edge.

## Model Results

| Model | F1 | Average precision |
|---|---:|---:|
| Random Forest baseline | 0.9737 | 0.9959 |
| First EdgeGNN | 0.1286 | 0.0682 |
| EdgeGNN with edge features | 0.1278 | 0.0780 |
| Balanced negative sampling EdgeGNN | 0.1263 | 0.0694 |

## Interpretation

Geometry-based classical baselines are extremely strong on this first sparse
graph. The Random Forest sees explicit pairwise geometry and can separate true
from fake candidate edges very effectively.

The first GNN variants recover many true edges but produce too many false
positives at the default threshold. Adding explicit geometric edge features
improves average precision slightly, but it does not yet close the gap to the
classical baseline.

Balanced negative sampling gives a cleaner training mode than heavily weighted
BCE, but the first 1:1 sampled run remains close to the previous GNN result.
This suggests that the current architecture and operating point still need work.

## Next Steps

- Explore stronger edge-aware architectures that use edge features during
  message passing, not only in the final edge classifier.
- Tune decision thresholds for each trained GNN checkpoint.
- Add hard-negative mining to focus training on geometrically plausible fake
  edges.
- Study graph construction cuts and candidate-edge density across events.
- Compare performance versus particle momentum, detector region, and hit count.

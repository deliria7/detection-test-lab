# Regression: PASS

Comparison of the explicitly recorded model/config changes.

Images: 500; changed prediction sets: 500.

| Metric | Baseline | Candidate | Delta | Allowed drop | Pass |
|---|---:|---:|---:|---:|---|
| map | 0.420374 | 0.497348 | +0.076974 | 0.010000 | True |
| recall | 0.522609 | 0.615511 | +0.092902 | 0.020000 | True |

Config changes:
- weights: weights/yolo11n.pt -> weights/yolo11s.pt (allowed=True)
- provenance.weights_sha256: 0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1 -> 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5 (allowed=True)

# Privacy-utility frontier

| Design | Mode | Noise | Epsilon | AP | Brier | ECE | Worst client AP | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| IID_LIKE | dp | 1.0 | 12.301691 | 0.091901 | 0.229308 | 0.438769 | 0.074715 | 32.896 |
| IID_LIKE | dp | 2.0 | 5.377728 | 0.076518 | 0.238301 | 0.449786 | 0.062656 | 33.490 |
| IID_LIKE | dp | 4.0 | 2.451506 | 0.032267 | 0.283472 | 0.446817 | 0.030178 | 37.780 |
| IID_LIKE | dp | 8.0 | 1.143151 | 0.079011 | 0.312604 | 0.404595 | 0.058083 | 35.411 |
| IID_LIKE | dp_secagg | 2.0 | 5.377728 | 0.060603 | 0.267778 | 0.472349 | 0.051210 | 42.016 |
| NON_IID_TEMPORAL_CATEGORY | dp | 1.0 | 12.301691 | 0.093305 | 0.231358 | 0.432660 | 0.038119 | 34.859 |
| NON_IID_TEMPORAL_CATEGORY | dp | 2.0 | 5.377728 | 0.076183 | 0.233791 | 0.440562 | 0.032265 | 36.215 |
| NON_IID_TEMPORAL_CATEGORY | dp | 4.0 | 2.451506 | 0.048860 | 0.223908 | 0.401826 | 0.015568 | 36.934 |
| NON_IID_TEMPORAL_CATEGORY | dp | 8.0 | 1.143151 | 0.032417 | 0.506789 | 0.639215 | 0.013251 | 35.804 |
| NON_IID_TEMPORAL_CATEGORY | dp_secagg | 2.0 | 5.377728 | 0.068429 | 0.211355 | 0.398773 | 0.020409 | 42.644 |

The frozen epsilon<=10 portfolio rule selected `dp` / `IID_LIKE` / noise 8.0, with epsilon 1.143151 and AP 0.079011. This is a prespecified selection, not a post-result cherry-pick. Communication is the exact 24,000-byte serialized model-payload lower bound; Flower did not expose protocol/share wire-byte telemetry.

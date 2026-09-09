# Grid-sharing loss on the Montreux tile (own embedding vs the grid node's embedding)

| run | spacing m | nodes / scenes | cos(own, node) median | p10 | kNN@10 own-vs-shared | rel. dist own→node / global |
|---|---|---|---|---|---|---|
| L0-like R=50 | 12.5 | 1011 / 1813 | 1.0000 | 0.9917 | 0.725 | 0.000 |
| L0-like R=50 | 25 | 499 / 1813 | 0.9941 | 0.9865 | 0.568 | 0.278 |
| L0-like R=50 | 50 | 214 / 1813 | 0.9898 | 0.9759 | 0.412 | 0.363 |
| L0-like R=50 | 100 | 72 / 1813 | 0.9774 | 0.9349 | 0.211 | 0.541 |
| L1-like R=100 | 12.5 | 1012 / 1814 | 1.0000 | 0.9963 | 0.751 | 0.000 |
| L1-like R=100 | 25 | 500 / 1814 | 0.9973 | 0.9945 | 0.592 | 0.216 |
| L1-like R=100 | 50 | 215 / 1814 | 0.9958 | 0.9907 | 0.438 | 0.267 |
| L1-like R=100 | 100 | 73 / 1814 | 0.9912 | 0.9740 | 0.229 | 0.385 |
| R=100 @0.5 m voxel | 12.5 | 1012 / 1814 | 1.0000 | 0.9959 | 0.740 | 0.000 |
| R=100 @0.5 m voxel | 25 | 500 / 1814 | 0.9974 | 0.9933 | 0.590 | 0.178 |
| R=100 @0.5 m voxel | 50 | 215 / 1814 | 0.9958 | 0.9874 | 0.440 | 0.227 |
| R=100 @0.5 m voxel | 100 | 73 / 1814 | 0.9902 | 0.9654 | 0.234 | 0.347 |

Reading: rel. dist is the own→node distance in units of the median scene-to-scene distance; kNN@10 says how much of the neighbourhood structure survives sharing. Choose the coarsest spacing whose loss is below the cross-card / bf16 drift already accepted as provenance.

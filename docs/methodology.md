# Methodology

The development of the WFN framework is rooted in domain alignment through physical agronomic invariances.

## Problem Formulation
Covariate shift is extreme in Agriculture Vision. A model encountering unseen sensor geometries or geographic traits experiences a dramatic breakdown in classification confidence.
Traditional Train-Time Domain Adaptation (e.g., CORAL, DANN) masks minority anomaly distributions beneath massive healthy crop spatial coverage. Expected Test-Time Adaptation operations exceed UAV edge computing latency limits.

## The Physical Invariance Hypothesis
Visual (RGB) textures differ wildly, but agronomic phenomena (chlorophyll stress, spectral deficiency) maintain a consistent manifold representation when transformed into physiological spectral coordinates (NDVI, ExG, GNDVI).

## Optimizing Flow
WFN trains under a multi-task learning regime encompassing:
1. $L_{seg}$ — Categorical Cross Entropy across available annotations (with minor class weights).
2. $L_{iso}$ — Deep Isometric Embedding penalty ensuring superpixel coordinates preserve intrinsic geodesic similarities derived from a K-Nearest Neighbor representation.

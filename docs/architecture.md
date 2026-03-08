# WFN Architecture

The Wasserstein Flow Network (WFN) is intrinsically designed to embed optimal transport within a forward-pass inference paradigm.

## 1. Agronomic-Informed Measure Network (AIMN)
- **Inputs:** High-resolution RGB+NIR imagery.
- **Indices Computed:** Normalized Difference Vegetation Index (NDVI), Excess Green (ExG), Green NDVI (GNDVI).
- **Process:** Superpixels are generated via SLIC. Each superpixel constructs an 8-dimensional descriptor encompassing spatial topology and statistical variations of the three spectral indices.
- **Embedding:** A 3-layer Multi-Layer Perceptron (MLP) projects this 8-dimensional space onto a unit 7-sphere ($L_2$ normalized). Thermal-scaled informativeness weights determine the relative importance of anomaly boundary pixels.

## 2. Source Prototype Bank
- Represents an Empirical Measure of the source domain's latent manifold.
- Updated via Exponential Moving Average (EMA) during training.
- Serves as the fixed anchor distributions during inference adaptation.

## 3. Max-Sliced Wasserstein Transport (MSWT)
- To bypass computational bottlenecks of exact Sinkhorn iterations, MSWT adopts a slice-based proxy across 64 learned projection directions ($e \in S^{d-1}$).
- Quantile matching projects Target embeddings onto the 1D prototype manifold constraints.
- A sparse iterative refinement strictly aligns the top 5% most uncertain representations to standard prototypes.

## 4. Decoder Segmenter 
- A minimal capacity 2-layer MLP translates the transported (or source) feature embedding vectors into segmentation logits (9-classes).
- Logits are mapped from superpixel geometries backwards to a high-resolution grid using bilinear upsampling.

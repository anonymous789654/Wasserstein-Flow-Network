# WFN: Wasserstein Flow Networks for Cross-Domain Agricultural Anomaly Segmentation

This repository contains the official, reproducible PyTorch implementation of the research paper: **"Wasserstein Flow Networks: Forward-Pass Optimal Transport for Cross-Domain Agricultural Anomaly Segmentation"**.

**IMPORTANT:** This repository is currently entirely **anonymous** to comply with double-blind review guidelines.

## 📌 Problem Statement & Objective
Cross-domain generalization remains a major obstacle for deploying aerial agricultural segmentation systems at scale. Models trained under one condition suffer severe degradation when applied to fields with different crop types, climates, or sensor modalities.

We propose **Wasserstein Flow Networks (WFN)**, a segmentation architecture in which optimal transport is embedded directly into the inference pipeline, enabling label-free cross-domain adaptation in a single forward pass without test-time optimization. 

WFN reduces cross-domain performance gaps by up to **61.2%** while operating efficiently at the edge.

## 🚀 Key Contributions
1. **Forward-Pass Optimal Transport**: An architecture perfectly embedding optimal transport as an inference operation.
2. **Agronomic-Informed Representations**: The Agronomic-Informed Measure Network (AIMN) computes vegetation spectral indices (NDVI, ExG, GNDVI) rather than raw RGB statistics to build empirical measures.
3. **Efficiency & Robustness**: WFN produces 52.3 mIoU on the Agriculture-Vision benchmark utilizing just 27.3M parameters and 47ms edge latency.

## 📂 Repository Structure
```
wfn/
├── configs/             # YAML configurations for experiments
├── data/                # Dataset loaders and augmentations
├── docs/                # Extended documentation and architecture diagrams
├── evaluation/          # Metrics and evaluation pipelines (mIoU extraction)
├── inference/           # Test-time edge inference scripts (Predictors)
├── models/              # Core WFN architectures (AIMN, MSWT, Decoders)
├── notebooks/           # Jupyter notebooks for exploratory analysis
├── scripts/             # Shell scripts for dataset downloads and bash runners
├── tests/               # Unit and integration tests
├── training/            # PyTorch training loops, loss functions, optimizers
├── README.md            # This documentation
└── requirements.txt     # Python dependencies
```

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/anonymous/wfn.git
   cd wfn
   ```

2. **Create a Python environment**:
   Using `conda`:
   ```bash
   conda env create -f environment.yml
   conda activate wfn
   ```
   Or using `venv`:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Install the `wfn` package**:
   ```bash
   pip install -e .
   ```

## 📊 Dataset Preparation

Implementation supports datasets such as **Agriculture-Vision**, **CWFID**, **PhenoBench**, and **WeedMap**. 
The repository expects the dataset in a standardized format. 

*Instructions for dataset downloading and formatting are available via the accompanying `scripts/download_dataset.sh`.*

## 🏋️ Training the Model

To train the WFN algorithm from scratch, run the modular training script utilizing our configs:
```bash
python training/train.py --config configs/training.yaml
```

The training process uses mixed precision, distributed training (if available), and automatically writes metrics to TensorBoard/WandB logging systems. 

## 🔍 Evaluation & Inference

For reproducible results under domain shift, use the evaluation pipeline.

```bash
# Evaluate on a target dataset (e.g. CWFID for geographic shift)
python evaluation/evaluate.py --config configs/config.yaml --weights checkpoints/best_wfn.pth
```

To run a single-image forward pass using the trained WFN:
```bash
python inference/predict.py --image path/to/target/field.png --weights checkpoints/best_wfn.pth --output path/to/save/map.png
```

## 📜 Citing This Work
If you use this code in your research, please refer to the `CITATION.cff` or include the anonymous citation below:
```bibtex
@inproceedings{anonymous2026wfn,
  author={Anonymous Authors},
  title={Wasserstein Flow Networks: Forward-Pass Optimal Transport for Cross-Domain Agricultural Anomaly Segmentation},
  booktitle={Anonymous CVPR Submission},
  year={2026}
}
```

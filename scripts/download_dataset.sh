#!/bin/bash
# download_dataset.sh
# Dummy script displaying how researchers should download and prepare datasets

echo "Downloading datasets for WFN Anomaly Segmentation..."

mkdir -p data/raw/agriculture_vision
mkdir -p data/raw/cwfid
mkdir -p data/raw/phenobench

echo "Dataset download instructions:"
echo "1. Agriculture-Vision: Follow instructions at https://github.com/SHI-Labs/Agriculture-Vision to download the dataset."
echo "   Extract contents to data/raw/agriculture_vision/"
echo "2. CWFID: Download from the official repository and extract to data/raw/cwfid/"
echo "3. PhenoBench: Download from the official repository and extract to data/raw/phenobench/"
echo ""
echo "Please ensure the dataset structure follows documentation in docs/methodology.md"

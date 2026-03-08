from setuptools import setup, find_packages

setup(
    name="wfn",
    version="1.0.0",
    description="Wasserstein Flow Networks for Cross-Domain Agricultural Anomaly Segmentation",
    author="Anonymous",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "albumentations>=1.3.0",
        "POT>=0.9.3",
        "opencv-python>=4.8.0",
        "scikit-image>=0.21.0",
        "imageio>=2.31.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "tensorboard>=2.13.0"
    ],
    python_requires=">=3.8",
)

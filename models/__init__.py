from .aimn import AIMN
from .mswt import MaxSlicedWassersteinTransport, SourcePrototypeBank
from .wfn import WassersteinFlowNetwork
from .losses import DeepIsometricEmbeddingLoss, WFNMultiTaskLoss

__all__ = [
    "AIMN",
    "MaxSlicedWassersteinTransport",
    "SourcePrototypeBank",
    "WassersteinFlowNetwork",
    "DeepIsometricEmbeddingLoss",
    "WFNMultiTaskLoss",
]

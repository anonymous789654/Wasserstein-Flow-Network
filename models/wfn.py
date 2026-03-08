import torch
import torch.nn as nn
import torch.nn.functional as F

from .aimn import AIMN
from .mswt import MaxSlicedWassersteinTransport, SourcePrototypeBank

class TransportedFeatureDecoder(nn.Module):
    """
    2-layer MLP decoder mapping transported embeddings to anomaly class logits.
    """
    def __init__(self, embed_dim=128, num_classes=9):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, z):
        """
        z: (B, N, D)
        Returns: logits (B, N, C)
        """
        return self.decoder(z)

class WassersteinFlowNetwork(nn.Module):
    """
    WFN Architecture.
    Combines:
    1. AIMN (Agronomic-Informed Measure Network)
    2. MSWT (Max-Sliced Wasserstein Transport)
    3. Source Prototype Bank
    4. Lightweight Segmentation Decoder
    """
    def __init__(self, in_channels=4, num_classes=9, embed_dim=128, n_segments=200, num_prototypes=512):
        super().__init__()
        self.num_classes = num_classes
        
        # 1. Feature Extractor
        self.aimn = AIMN(in_channels=in_channels, n_segments=n_segments, embed_dim=embed_dim)
        
        # 2. Source Prototype Bank
        self.prototype_bank = SourcePrototypeBank(num_prototypes=num_prototypes, embed_dim=embed_dim)
        
        # 3. Transport Layer
        self.mswt = MaxSlicedWassersteinTransport(embed_dim=embed_dim)
        
        # 4. Decoder
        self.decoder = TransportedFeatureDecoder(embed_dim=embed_dim, num_classes=num_classes)

    def forward(self, x, domain='source'):
        """
        x: Input image tensor (B, C, H, W)
        domain: 'source' (training) or 'target' (inference adaptation)
        """
        B, C, H, W = x.shape
        
        # Extract empirical measure features
        # z: (B, N, D), alpha: (B, N), segments: (B, H, W) -> spatial segment assignments
        z, alpha, segments, v_descriptors = self.aimn(x)
        
        if domain == 'source':
            # During source training, update the prototype bank with EMA
            if self.training:
                self.prototype_bank.update(z)
            z_dec = z
        else:
            # During target inference, perform single-pass MSWT alignment
            z_dec = self.mswt(z, alpha, self.prototype_bank.bank.detach())
            
        # Decode embeddings to superpixel logits
        logits_superpixel = self.decoder(z_dec) # (B, N, num_classes)
        
        # Map superpixel logits back to dense image space
        # Initialize dense logits: (B, num_classes, H, W)
        dense_logits = torch.zeros(B, self.num_classes, H, W, device=x.device)
        
        for b in range(B):
            seg_b = segments[b] # (H, W)
            # Gather logits for each spatial pixel based on its segment ID
            # logits_superpixel[b] shape: (N, num_classes)
            # seg_b shape: (H, W) with values in [0, N-1]
            
            # Use advanced indexing to map N classes to HxW spatial grid
            # Shape of gathered: (H, W, num_classes)
            mapped_logits = logits_superpixel[b, seg_b]
            
            # Transpose to (num_classes, H, W)
            dense_logits[b] = mapped_logits.permute(2, 0, 1)
            
        return dense_logits, z, v_descriptors

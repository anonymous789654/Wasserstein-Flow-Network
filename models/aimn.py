import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.segmentation import slic
import numpy as np

class SpectralIndexExtractor(nn.Module):
    """
    Computes vegetation spectral indices from multispectral imagery (RGB + NIR).
    Expected input shape: (B, C, H, W) where C=4 corresponds to R, G, B, NIR.
    """
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        # Assuming channel order: 0: R, 1: G, 2: B, 3: NIR
        R = x[:, 0, :, :]
        G = x[:, 1, :, :]
        B = x[:, 2, :, :]
        NIR = x[:, 3, :, :]

        # Normalized Difference Vegetation Index (NDVI)
        ndvi = (NIR - R) / torch.clamp(NIR + R, min=self.eps)
        # Excess Green (ExG)
        exg = 2 * G - R - B
        # Green NDVI (GNDVI)
        gndvi = (NIR - G) / torch.clamp(NIR + G, min=self.eps)

        # Output shape: (B, 3, H, W)
        return torch.stack([ndvi, exg, gndvi], dim=1)


def slic_superpixels(image_tensor, n_segments=200, compactness=10):
    """
    Computes SLIC superpixels for a batched image tensor.
    Slic operates on numpy arrays, so this is non-differentiable 
    and done on the CPU via skimage.
    """
    device = image_tensor.device
    B, C, H, W = image_tensor.shape
    segments_list = []
    
    # Detach and move to CPU for skimage processing
    images_np = image_tensor.detach().cpu().numpy().transpose(0, 2, 3, 1) # (B, H, W, C)
    
    for i in range(B):
        # Compute SLIC
        seg = slic(images_np[i], n_segments=n_segments, compactness=compactness, channel_axis=-1, start_label=0)
        segments_list.append(torch.from_numpy(seg).to(device))
        
    return torch.stack(segments_list, dim=0) # (B, H, W)

class AIMN(nn.Module):
    """
    Agronomic-Informed Measure Network (AIMN).
    Constructs an empirical measure from raw imagery by extracting spectral indices,
    computing superpixel descriptors, and embedding them onto a unit hypersphere.
    """
    def __init__(self, in_channels=4, n_segments=200, embed_dim=128, tau=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.n_segments = n_segments
        self.tau = tau
        self.embed_dim = embed_dim
        
        self.spectral_extractor = SpectralIndexExtractor()
        
        # 8-dimensional agronomic descriptor MLP
        self.embedding_net = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )

    def extract_superpixel_descriptors(self, spectral_indices, segments):
        """
        Extracts 8-dimensional descriptors mapping statistics over superpixels.
        Input:
            spectral_indices: (B, 3, H, W) [NDVI, ExG, GNDVI]
            segments: (B, H, W)
        Output:
            descriptors: (B, N, 8) where N is number of superpixels
        """
        B, C, H, W = spectral_indices.shape
        # Flatten spatial dims
        # indices_flat: (B, 3, H*W)
        indices_flat = spectral_indices.view(B, C, -1)
        # seg_flat: (B, H*W)
        seg_flat = segments.view(B, -1)
        
        device = spectral_indices.device
        descriptors = []
        variances_list = []
        
        # Process each item in batch
        for b in range(B):
            n_superpixels = int(seg_flat[b].max().item()) + 1
            batch_desc = []
            batch_var = []
            
            for s in range(n_superpixels):
                mask = (seg_flat[b] == s)
                area = mask.sum().float()
                if area == 0:
                    # In case of empty segment, use zero vector
                    batch_desc.append(torch.zeros(8, device=device))
                    batch_var.append(torch.tensor(0.0, device=device))
                    continue
                
                # Spectral values in this superpixel: (3, num_pixels_in_superpixel)
                vals = indices_flat[b, :, mask]
                
                # Means
                mean_vals = vals.mean(dim=1)
                # Std (clamp to 0 to avoid NaNs for single pixel)
                std_vals = vals.std(dim=1, unbiased=False)
                
                # Area normalized
                norm_area = area / (H * W)
                
                # Approximate elongation directly using bounding box aspect ratio
                # Note: Exact minimum bounding ellipse is computationally heavy for pure torch
                # We approximate by spatial variance 
                y_coords, x_coords = torch.where(segments[b] == s)
                if len(y_coords) > 1:
                    vy = y_coords.float().var()
                    vx = x_coords.float().var()
                    # elongation = min(var) / max(var) for approximation
                    var_max = torch.max(vy, vx) + 1e-6
                    var_min = torch.min(vy, vx) + 1e-6
                    elongation = var_min / var_max
                else:
                    elongation = torch.tensor(1.0, device=device)
                    
                # Descriptor: [mean_NDVI, std_NDVI, mean_ExG, std_ExG, mean_GNDVI, std_GNDVI, area, elongation]
                desc = torch.cat([
                    mean_vals[0].unsqueeze(0), std_vals[0].unsqueeze(0),
                    mean_vals[1].unsqueeze(0), std_vals[1].unsqueeze(0),
                    mean_vals[2].unsqueeze(0), std_vals[2].unsqueeze(0),
                    norm_area.unsqueeze(0), elongation.unsqueeze(0)
                ])
                batch_desc.append(desc)
                
                # Sum of variances across channels for informativeness weighting
                batch_var.append(std_vals.sum())
                
            descriptors.append(torch.stack(batch_desc))
            variances_list.append(torch.stack(batch_var))
            
        return torch.stack(descriptors), torch.stack(variances_list)
        
    def forward(self, x):
        """
        Forward pass for AIMN.
        Returns:
            - z_norm: L2-normalized embeddings for superpixels (B, N, D)
            - alpha: Thermal weights (B, N)
            - segments: original segment assignments (B, H, W)
        """
        # 1. Compute spectral indices
        indices = self.spectral_extractor(x)  # (B, 3, H, W)
        
        # 2. Compute SLIC superpixels
        # We use CPU slic algorithm; inference overhead is acceptable offline
        segments = slic_superpixels(indices, n_segments=self.n_segments)
        
        # 3. Extract descriptors and variance
        v, sigma = self.extract_superpixel_descriptors(indices, segments) # v: (B, N, 8), sigma: (B, N)
        
        # 4. Map via deep isotropic embedding network
        z = self.embedding_net(v) # (B, N, D)
        
        # Normalize to unit hypersphere
        z_norm = F.normalize(z, p=2, dim=-1)
        
        # 5. Compute thermal informativeness weights
        # alpha_i = softmax(tau * sigma_i)
        alpha = F.softmax(self.tau * sigma, dim=-1) # (B, N)
        
        return z_norm, alpha, segments, v

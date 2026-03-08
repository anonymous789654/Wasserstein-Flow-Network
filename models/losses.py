import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepIsometricEmbeddingLoss(nn.Module):
    """
    DIsE Loss: Preserves geodesic distances between agronomic descriptors 
    in the embedding space.
    """
    def __init__(self, k_neighbors=5):
        super().__init__()
        self.k_neighbors = k_neighbors

    def forward(self, z, v):
        """
        z: embeddings (B, N, D)
        v: agronomic descriptors (B, N, 8)
        """
        B, N, D = z.shape
        loss = 0.0
        
        for b in range(B):
            zb = z[b] # (N, D)
            vb = v[b] # (N, 8)
            
            # Compute pairwise Euclidean distances in V space as proxy for Geodesic
            # vb_dist: (N, N)
            v_dist = torch.cdist(vb, vb, p=2)
            
            # Compute pairwise distances in Z space
            # zb_dist: (N, N)
            z_dist = torch.cdist(zb, zb, p=2)
            
            # To avoid O(N^2) dense computation penalty, sample K nearest neighbors in V space
            _, indices = torch.topk(v_dist, k=self.k_neighbors+1, largest=False, dim=-1)
            # indices: (N, K+1) - includes self match at index 0
            
            indices = indices[:, 1:] # (N, K)
            
            # Gather distances
            col_indices = indices.flatten()
            row_indices = torch.arange(N, device=z.device).repeat_interleave(self.k_neighbors)
            
            v_knn_dist = v_dist[row_indices, col_indices]
            z_knn_dist = z_dist[row_indices, col_indices]
            
            # Liso = E [(|zi - zj|^2 - dG(vi, vj))^2]
            batch_loss = F.mse_loss(z_knn_dist**2, v_knn_dist)
            loss += batch_loss
            
        return loss / B

class WFNMultiTaskLoss(nn.Module):
    """
    Combined loss for WFN model:
    L = L_seg + lambda * L_iso
    """
    def __init__(self, lambda_iso=0.1, ignore_index=-100):
        super().__init__()
        self.seg_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.iso_loss = DeepIsometricEmbeddingLoss()
        self.lambda_iso = lambda_iso

    def forward(self, preds, targets, z, v):
        """
        preds: dense logits (B, C, H, W)
        targets: dense labels (B, H, W)
        z: superpixel embeddings (B, N, D)
        v: agronomic descriptors (B, N, 8)
        """
        l_seg = self.seg_loss(preds, targets)
        l_iso = self.iso_loss(z, v)
        
        return l_seg + self.lambda_iso * l_iso, l_seg, l_iso

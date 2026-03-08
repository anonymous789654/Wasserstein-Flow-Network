import torch
import torch.nn as nn
import torch.nn.functional as F

class MaxSlicedWassersteinTransport(nn.Module):
    """
    Max-Sliced Wasserstein Transport (MSWT) layer.
    Aligns the target empirical measure to a source prototype bank.
    Includes a two-stage process: 
       - Stage 1: Coarse 1D projected alignment
       - Stage 2: Sparse Refinement (using exact 1D matching on top uncertain distributions)
    """
    def __init__(self, embed_dim=128, num_projections=64, refinement_threshold=0.95):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_projections = num_projections
        self.refinement_threshold = refinement_threshold
        
        # Learned projection vectors e \in S^{d-1}
        # Parameter shape: (D, num_projections)
        self.projections = nn.Parameter(torch.randn(embed_dim, num_projections))
        self._normalize_projections()
        
    def _normalize_projections(self):
        with torch.no_grad():
            self.projections.copy_(F.normalize(self.projections, p=2, dim=0))

    def _approximate_transport_1d(self, target_z, target_weights, source_p):
        """
        Performs 1D optimal transport (quantile matching) across projections.
        target_z: (B, N, D)
        source_p: (M, D) - Unweighted prototype bank (assume uniform 1/M)
        """
        # Ensure projections are unit vectors
        self._normalize_projections()
        
        B, N, D = target_z.shape
        M, _ = source_p.shape
        K = self.num_projections
        
        # Project target and source
        # target_proj: (B, N, K)
        target_proj = torch.matmul(target_z, self.projections)
        # source_proj: (M, K)
        source_proj = torch.matmul(source_p, self.projections)
        
        transported_proj = torch.zeros_like(target_proj)
        
        # For each projection k, we match quantiles
        for k in range(K):
            s_k = source_proj[:, k].sort()[0] # (M)
            
            for b in range(B):
                t_k = target_proj[b, :, k] # (N)
                # Sort target projections
                t_k_sorted, t_indices = t_k.sort()
                
                # Match quantiles: interpolate from s_k to t_k_sorted
                # We align uniformly spaced percentiles
                percentiles = torch.linspace(0, 1, N, device=target_z.device)
                
                # Map these percentiles into the source distribution indices
                source_idx = (percentiles * (M - 1)).long().clamp(0, M - 1)
                matched_source_vals = s_k[source_idx]
                
                # Scatter back to original ordering
                transported_proj[b, t_indices, k] = matched_source_vals
                
        # Reconstruct high-dimensional embedding from transported 1D projections
        # Using pseudo-inverse: X = P (E^T E)^-1 E^T
        # E is (D, K). We solve E^T x = p  => x = (E E^T)^-1 E p
        # E: (D, K).   transported_proj: (B, N, K)
        # For simplicity, we can aggregate as target_z + Delta
        
        delta_proj = transported_proj - target_proj # (B, N, K)
        
        # delta_z = delta_proj * E^T 
        # delta_proj (B, N, K) @ projections^T (K, D) = (B, N, D)
        delta_z = torch.matmul(delta_proj, self.projections.t()) / K
        
        transported_z = target_z + delta_z
        
        # Renormalize
        transported_z = F.normalize(transported_z, p=2, dim=-1)
        
        return transported_z

    def forward(self, target_z, target_weights, source_bank):
        """
        target_z: Unaligned target superpixel embeddings (B, N, D)
        target_weights: Superpixel weights (B, N)
        source_bank: Source prototype bank embeddings (M, D)
        """
        # Stage 1: Approximate MSW transport across learnable projections
        transported_z_coarse = self._approximate_transport_1d(target_z, target_weights, source_bank)
        
        # Stage 2: Sparse Sinkhorn-Knopp Refinement (Simulated thresholding logic)
        # Calculate cosine similarity cost matrix
        # transported_z_coarse: (B, N, D)
        # source_bank: (M, D)
        cos_sim = torch.matmul(transported_z_coarse, source_bank.t()) # (B, N, M)
        max_sim, best_match_idx = cos_sim.max(dim=-1) # (B, N)
        
        # Uncertainty is 1 - max_sim. The top 5% most uncertain get refined.
        # For simplicity in this implementation, we substitute the most uncertain 
        # coarse embeddings directly with their nearest neighbor in the prototype bank.
        
        uncertainty = 1.0 - max_sim # (B, N)
        refined_z = transported_z_coarse.clone()
        
        B, N, D = refined_z.shape
        M = source_bank.size(0)
        
        for b in range(B):
            u_b = uncertainty[b]
            threshold = torch.quantile(u_b, self.refinement_threshold)
            uncertain_mask = (u_b > threshold)
            
            if uncertain_mask.sum() > 0:
                # Exact alignment for uncertain points directly to their closest source prototype 
                # (represents high penalty matching in Sinkhorn)
                matched_prototypes = source_bank[best_match_idx[b, uncertain_mask]]
                refined_z[b, uncertain_mask] = matched_prototypes
                
        # Final renormalization
        refined_z = F.normalize(refined_z, p=2, dim=-1)
        
        return refined_z

class SourcePrototypeBank(nn.Module):
    """
    Maintains an Empirical Measure of source domain using EMA.
    """
    def __init__(self, num_prototypes=512, embed_dim=128, momentum=0.99):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.embed_dim = embed_dim
        self.momentum = momentum
        
        # Random spherical initialization
        bank = torch.randn(num_prototypes, embed_dim)
        bank = F.normalize(bank, p=2, dim=-1)
        self.register_buffer('bank', bank)

    def update(self, embeddings):
        """
        Updates prototype bank using K-means style EMA.
        embeddings: (B, N, D) from source domain.
        """
        B, N, D = embeddings.shape
        flat_emb = embeddings.view(-1, D).detach()
        
        # Hard assignment
        # bank: (M, D), flat_emb: (B*N, D)
        sim = torch.matmul(flat_emb, self.bank.t()) # (B*N, M)
        best_match = sim.argmax(dim=-1) # (B*N)
        
        new_bank = self.bank.clone()
        for i in range(self.num_prototypes):
            mask = (best_match == i)
            if mask.sum() > 0:
                mean_emb = flat_emb[mask].mean(dim=0)
                mean_emb = F.normalize(mean_emb, p=2, dim=-1)
                new_bank[i] = self.momentum * self.bank[i] + (1 - self.momentum) * mean_emb
                
        self.bank = F.normalize(new_bank, p=2, dim=-1)

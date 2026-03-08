import torch
import unittest
from models.aimn import AIMN
from models.mswt import MaxSlicedWassersteinTransport
from models.wfn import WassersteinFlowNetwork

class TestWFNComponents(unittest.TestCase):

    def setUp(self):
        self.device = torch.device('cpu')  # Run tests on cpu to be hardware-agnostic

    def test_aimn_output_shapes(self):
        # Batch size 2, 4 channels (RGB+NIR), 128x128 resolution
        x = torch.rand(2, 4, 128, 128)
        model = AIMN(in_channels=4, n_segments=50, embed_dim=128)
        z_norm, alpha, segments, v = model(x)
        
        self.assertEqual(z_norm.shape[0], 2)
        self.assertEqual(z_norm.shape[-1], 128)
        self.assertEqual(alpha.shape[0], 2)
        self.assertEqual(segments.shape, (2, 128, 128))
        self.assertEqual(v.shape[-1], 8)
        
    def test_mswt_transport(self):
        embed_dim = 128
        N, M = 50, 512
        B = 2
        
        target_z = torch.randn(B, N, embed_dim)
        target_weights = torch.rand(B, N)
        source_bank = torch.randn(M, embed_dim)
        
        model = MaxSlicedWassersteinTransport(embed_dim=embed_dim)
        transported = model(target_z, target_weights, source_bank)
        
        # Check output is normalized and shape matches target
        self.assertEqual(transported.shape, target_z.shape)
        norms = torch.norm(transported, p=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms)))

    def test_wfn_forward(self):
        model = WassersteinFlowNetwork(in_channels=4, num_classes=9, embed_dim=128, n_segments=50)
        x = torch.rand(2, 4, 128, 128)
        
        # Source domain 
        preds_source, z_s, v_s = model(x, domain='source')
        self.assertEqual(preds_source.shape, (2, 9, 128, 128))
        
        # Target domain
        preds_target, z_t, v_t = model(x, domain='target')
        self.assertEqual(preds_target.shape, (2, 9, 128, 128))

if __name__ == '__main__':
    unittest.main()

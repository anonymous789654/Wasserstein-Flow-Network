import os
import glob
import numpy as np
import imageio.v3 as imageio
import cv2
import torch
from torch.utils.data import Dataset

class AgricultureVisionDataset(Dataset):
    """
    Dataset loader for Agricultural imagery consisting of RGB + NIR channels.
    Assumes matching filenames in images_dir and labels_dir.
    Images should be .png or .tif containing 4 channels.
    """
    def __init__(self, images_dir, labels_dir=None, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        
        # Collect image paths
        self.image_paths = sorted(
            glob.glob(os.path.join(self.images_dir, "*.png")) + 
            glob.glob(os.path.join(self.images_dir, "*.tif"))
        )
        
        if self.labels_dir:
            self.label_paths = sorted(
                glob.glob(os.path.join(self.labels_dir, "*.png")) + 
                glob.glob(os.path.join(self.labels_dir, "*.tif"))
            )
            assert len(self.image_paths) == len(self.label_paths), "Mismatch between images and labels"
        else:
            self.label_paths = None

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image (assuming R, G, B, NIR in order)
        # Using imageio for broad multi-channel format support
        try:
            image = imageio.imread(img_path)
        except Exception:
            # Fallback to cv2
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if image is not None and image.shape[-1] >= 3:
                # BGR to RGB
                image[..., :3] = image[..., :3][..., ::-1]
                
        # Ensure 4-channels
        if image is None:
            raise IOError(f"Failed to load image at {img_path}")

        # Loading mask if available
        mask = None
        if self.label_paths:
            mask_path = self.label_paths[idx]
            try:
                mask = imageio.imread(mask_path)
            except Exception:
                mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        
        if self.transform:
            if mask is not None:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            else:
                augmented = self.transform(image=image)
                image = augmented['image']
        
        # To tensor
        # image: (C, H, W). Albumentations ToTensorV2 handles this if used.
        # Fallback tensor conversion
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
            
        if mask is not None:
            if not isinstance(mask, torch.Tensor):
                mask = torch.from_numpy(mask.copy()).long()
            return image, mask
            
        return image

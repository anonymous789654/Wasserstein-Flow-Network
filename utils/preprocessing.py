import numpy as np

def normalize_minmax(img):
    """
    Min-max normalization for a numpy array.
    """
    min_val = img.min()
    max_val = img.max()
    if max_val - min_val > 1e-8:
        return (img - min_val) / (max_val - min_val)
    return img

def ensure_shape(img):
    """
    Ensures image is 3D (H, W, C).
    """
    if len(img.shape) == 2:
        return np.expand_dims(img, axis=-1)
    return img

import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms(image_size=512):
    """
    Data augmentation pipeline for training.
    """
    return A.Compose([
        A.RandomCrop(width=image_size, height=image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        # Assuming our model normalizes inputs directly or uses raw 0-1 values.
        # WFN index computation handles raw channel values.
        ToTensorV2()
    ])

def get_val_transforms(image_size=512):
    """
    Validation and Test data preprocessing.
    """
    return A.Compose([
        A.CenterCrop(width=image_size, height=image_size),
        ToTensorV2()
    ])

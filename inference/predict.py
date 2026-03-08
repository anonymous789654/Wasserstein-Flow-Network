import os
import argparse
import imageio.v3 as imageio
import cv2
import torch
import numpy as np

from models import WassersteinFlowNetwork
from data.transforms import get_val_transforms
from utils.logger import get_logger

def parse_args():
    parser = argparse.ArgumentParser(description="WFN Edge Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input multispectral image")
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights")
    parser.add_argument("--output", type=str, default="output.png", help="Path to save output prediction")
    parser.add_argument("--num_classes", type=int, default=9, help="Number of anomaly classes")
    return parser.parse_args()

def main():
    args = parse_args()
    logger = get_logger("Predictor")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = WassersteinFlowNetwork(
        in_channels=4,
        num_classes=args.num_classes,
        embed_dim=128,
        n_segments=200,
        num_prototypes=512
    ).to(device)
    
    if os.path.exists(args.weights):
        ckpt = torch.load(args.weights, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        logger.error(f"Weights file not found at {args.weights}")
        return
        
    model.eval()
    
    # Load image
    try:
        image = imageio.imread(args.image)
    except Exception:
        image = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
        if image is not None and image.shape[-1] >= 3:
            image[..., :3] = image[..., :3][..., ::-1]
            
    if image is None:
        logger.error("Failed to read input image.")
        return
        
    # Transform
    transform = get_val_transforms(image_size=512)
    augmented = transform(image=image)
    image_tensor = augmented['image'].unsqueeze(0).to(device) # (1, C, H, W)
    
    # Inference (Target Domain MSWT active)
    with torch.no_grad():
        preds, _, _ = model(image_tensor, domain='target')
        pred_class = preds.argmax(dim=1).squeeze(0).cpu().numpy() # (H, W)
        
    # Color mapping for visualization (simple randomized colormap for 9 classes)
    colors = np.random.randint(0, 255, size=(args.num_classes, 3), dtype=np.uint8)
    # Ensure background (class 0) is black
    colors[0] = [0, 0, 0]
    
    h, w = pred_class.shape
    vis_img = np.zeros((h, w, 3), dtype=np.uint8)
    
    for c in range(args.num_classes):
        vis_img[pred_class == c] = colors[c]
        
    # Save output
    imageio.imwrite(args.output, vis_img)
    logger.info(f"Prediction saved to {args.output}")

if __name__ == "__main__":
    main()

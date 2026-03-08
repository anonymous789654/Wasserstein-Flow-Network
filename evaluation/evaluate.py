import os
import argparse
import yaml
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from models import WassersteinFlowNetwork
from data import AgricultureVisionDataset, get_val_transforms
from evaluation.metrics import runningScore
from utils.logger import get_logger

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Wasserstein Flow Networks")
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    return parser.parse_args()

def main():
    args = parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        
    logger = get_logger("Evaluation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dataset
    dataset = AgricultureVisionDataset(
        images_dir=config["dataset"]["target_images_dir"],
        labels_dir=config["dataset"]["target_labels_dir"],
        transform=get_val_transforms()
    )
    
    loader = DataLoader(
        dataset,
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False,
        num_workers=config["evaluation"]["num_workers"]
    )
    
    # Model
    model = WassersteinFlowNetwork(
        in_channels=config["dataset"]["in_channels"],
        num_classes=config["dataset"]["num_classes"],
        embed_dim=config["model"]["embed_dim"],
        n_segments=config["model"]["n_segments"],
        num_prototypes=config["model"]["num_prototypes"]
    ).to(device)
    
    # Load weights
    weights_path = config["evaluation"]["weights"]
    if os.path.exists(weights_path):
        logger.info(f"Loading weights from {weights_path}")
        ckpt = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        logger.warning(f"Weights file not found at {weights_path}. Evaluating with random initialization.")
        
    model.eval()
    
    metrics = runningScore(n_classes=config["dataset"]["num_classes"])
    
    pbar = tqdm(loader, desc="Evaluating (Cross-Domain Forward Pass)")
    
    with torch.no_grad():
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.numpy()
            
            # Domain Adaptation: 'target' domain triggers MSWT forward-pass alignment
            preds, _, _ = model(images, domain='target')
            
            # preds: (B, C, H, W)
            preds_class = preds.argmax(dim=1).cpu().numpy()
            
            metrics.update(targets, preds_class)
            
    scores, class_iou = metrics.get_scores()
    
    logger.info("Evaluation Complete")
    logger.info(f"Mean IoU: {scores['Mean IoU']:.4f}")
    logger.info(f"Pixel Accuracy: {scores['Pixel Acc']:.4f}")
    
    for cls_idx, iou in class_iou.items():
        logger.info(f"Class {cls_idx} IoU: {iou:.4f}")

if __name__ == "__main__":
    main()

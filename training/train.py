import argparse
import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from models import WassersteinFlowNetwork, WFNMultiTaskLoss
from data import AgricultureVisionDataset, get_train_transforms, get_val_transforms
from training.trainer import Trainer

def parse_args():
    parser = argparse.ArgumentParser(description="Train Wasserstein Flow Networks")
    parser.add_argument("--config", type=str, required=True, help="Path to training config.yaml")
    return parser.parse_args()

def main():
    args = parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Datasets and Loaders
    train_dataset = AgricultureVisionDataset(
        images_dir=config["dataset"]["train_images_dir"],
        labels_dir=config["dataset"]["train_labels_dir"],
        transform=get_train_transforms()
    )
    
    val_dataset = AgricultureVisionDataset(
        images_dir=config["dataset"]["val_images_dir"],
        labels_dir=config["dataset"]["val_labels_dir"],
        transform=get_val_transforms()
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True
    )
    
    # Model
    model = WassersteinFlowNetwork(
        in_channels=config["dataset"]["in_channels"],
        num_classes=config["dataset"]["num_classes"],
        embed_dim=config["model"]["embed_dim"],
        n_segments=config["model"]["n_segments"],
        num_prototypes=config["model"]["num_prototypes"]
    ).to(device)
    
    # Criterion & Optimizer
    criterion = WFNMultiTaskLoss(
        lambda_iso=config["training"]["lambda_iso"],
        ignore_index=config["training"]["ignore_index"]
    ).to(device)
    
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"])
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["training"]["epochs"])
    
    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config
    )
    
    trainer.fit()

if __name__ == "__main__":
    main()

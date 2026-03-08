import os
import torch
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from utils.logger import get_logger

class Trainer:
    """
    Handles the training and validation loop for Wasserstein Flow Networks.
    """
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        
        self.epochs = config["training"].get("epochs", 100)
        self.save_dir = config["training"].get("save_dir", "checkpoints")
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.logger = get_logger("Trainer", os.path.join(self.save_dir, "train.log"))
        
        self.scaler = GradScaler()
        self.best_loss = float('inf')

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        total_seg_loss = 0.0
        total_iso_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs} [Train]")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast():
                # Forward pass: domain='source' builds the prototype bank
                preds, z, v = self.model(images, domain='source')
                
                loss, l_seg, l_iso = self.criterion(preds, targets, z, v)
                
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            total_seg_loss += l_seg.item()
            if isinstance(l_iso, torch.Tensor):
                total_iso_loss += l_iso.item()
            else:
                total_iso_loss += l_iso

            pbar.set_postfix({"Loss": loss.item(), "Seg": l_seg.item()})
            
        avg_loss = total_loss / len(self.train_loader)
        self.logger.info(f"Epoch {epoch} Train - Loss: {avg_loss:.4f} "
                         f"| Seg: {total_seg_loss/len(self.train_loader):.4f} "
                         f"| Iso: {total_iso_loss/len(self.train_loader):.4f}")
        return avg_loss

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0.0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.epochs} [Val]")
        
        for images, targets in pbar:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            
            with autocast():
                # During validation, we use 'source' domain mode as well, 
                # since we're measuring in-domain accuracy. 
                # 'target' mode is for cross-domain adaptation without labels.
                preds, z, v = self.model(images, domain='source')
                loss, _, _ = self.criterion(preds, targets, z, v)
                
            total_loss += loss.item()
            pbar.set_postfix({"Loss": loss.item()})
            
        avg_loss = total_loss / len(self.val_loader)
        self.logger.info(f"Epoch {epoch} Val - Loss: {avg_loss:.4f}")
        return avg_loss

    def fit(self):
        self.logger.info(f"Starting training for {self.epochs} epochs on {self.device}")
        
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate(epoch)
            
            if self.scheduler is not None:
                self.scheduler.step()
                
            # Saving checkpoints
            ckpt = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_loss': val_loss
            }
            torch.save(ckpt, os.path.join(self.save_dir, "last_wfn.pth"))
            
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                torch.save(ckpt, os.path.join(self.save_dir, "best_wfn.pth"))
                self.logger.info(f"New best model saved! Loss: {self.best_loss:.4f}")
                
        self.logger.info("Training complete.")

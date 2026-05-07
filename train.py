import os
import argparse
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

from config import Config
from dataset import get_dataloaders
from model import MobileNetV2_UNet

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_seed(seed=42):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_iou(preds, labels, num_classes, ignore_index=255):
    """Calculates Intersection over Union (IoU) per class and mean IoU."""
    preds = torch.argmax(preds, dim=1)
    valid_mask = (labels != ignore_index)
    preds = preds[valid_mask]
    labels = labels[valid_mask]
    
    ious = []
    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (labels == cls)
        intersection = (pred_inds & target_inds).sum().item()
        union = pred_inds.sum().item() + target_inds.sum().item() - intersection
        if union == 0:
            ious.append(float('nan'))  # If there is no ground truth, do not include in mIoU
        else:
            ious.append(float(intersection) / float(max(union, 1)))
            
    valid_ious = [iou for iou in ious if not np.isnan(iou)]
    miou = sum(valid_ious) / len(valid_ious) if valid_ious else 0.0
    return miou

def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        
        # Use Automatic Mixed Precision (AMP) for speed and memory efficiency
        with autocast(enabled=Config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, masks)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * images.size(0)
        
    return total_loss / len(loader.dataset)

@torch.no_grad()
def validate_epoch(model, loader, criterion, num_classes, device):
    model.eval()
    total_loss = 0.0
    total_miou = 0.0
    
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        
        with autocast(enabled=Config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, masks)
            
        total_loss += loss.item() * images.size(0)
        miou = calculate_iou(outputs, masks, num_classes, Config.IGNORE_INDEX)
        total_miou += miou
        
    return total_loss / len(loader.dataset), total_miou / len(loader)

def main(args):
    set_seed(42)
    device = torch.device(Config.DEVICE)
    logger.info(f"Using device: {device}, AMP enabled: {Config.USE_AMP}")
    
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    
    # Setup for chosen stage
    if args.stage == 1:
        num_classes = Config.STAGE1_CLASSES
        save_path = Config.STAGE1_CHECKPOINT
        logger.info("Training Stage 1 (Vegetation vs Non-Vegetation)")
    else:
        num_classes = Config.STAGE2_CLASSES
        save_path = Config.STAGE2_CHECKPOINT
        logger.info("Training Stage 2 (4 Vegetation Classes)")
        
    train_loader, val_loader = get_dataloaders(stage=args.stage)
    model = MobileNetV2_UNet(num_classes=num_classes).to(device)
    
    # CrossEntropyLoss automatically ignores the specified index
    criterion = nn.CrossEntropyLoss(ignore_index=Config.IGNORE_INDEX)
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scaler = GradScaler(enabled=Config.USE_AMP)
    
    best_miou = 0.0
    
    for epoch in range(1, Config.NUM_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_miou = validate_epoch(model, val_loader, criterion, num_classes, device)
        
        logger.info(f"Epoch [{epoch}/{Config.NUM_EPOCHS}] - "
                    f"Train Loss: {train_loss:.4f} - "
                    f"Val Loss: {val_loss:.4f} - Val mIoU: {val_miou:.4f}")
        
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), save_path)
            logger.info(f"-> Saved new best model with mIoU: {best_miou:.4f} to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Two-Stage Vegetation Segmenter")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True, 
                        help="Which stage to train: 1 (Binary Veg) or 2 (4-class Veg)")
    args = parser.parse_args()
    
    main(args)

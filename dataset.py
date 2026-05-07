import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import Config

class VegetationDataset(Dataset):
    """
    Dataset class for Two-Stage Vegetation Segmentation.
    Handles loading images, mapping masks based on the current stage,
    and applying albumentations transforms.
    """
    def __init__(self, image_dir, mask_dir, stage=1, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.stage = stage
        self.transform = transform
        
        # Filter out corrupted or unreadable images
        self.images = []
        self.masks = []
        self._validate_files()
        
    def _validate_files(self):
        """Safely checks if image and mask pairs exist."""
        if not os.path.exists(self.image_dir) or not os.path.exists(self.mask_dir):
            print(f"Warning: Directory not found - {self.image_dir} or {self.mask_dir}")
            return

        valid_exts = {".png", ".jpg", ".jpeg"}
        for img_name in sorted(os.listdir(self.image_dir)):
            if not any(img_name.lower().endswith(ext) for ext in valid_exts):
                continue
                
            img_path = os.path.join(self.image_dir, img_name)
            # Support masks in png format with the same base name
            mask_name = os.path.splitext(img_name)[0] + ".png"
            mask_path = os.path.join(self.mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                self.images.append(img_path)
                self.masks.append(mask_path)
                
    def __len__(self):
        return len(self.images)

    def _map_mask(self, mask):
        """Maps original dataset labels to the target stage labels."""
        mapped_mask = np.full_like(mask, Config.IGNORE_INDEX, dtype=np.int64)
        
        if self.stage == 1:
            mapping = Config.STAGE1_MAPPING
        else:
            mapping = Config.STAGE2_MAPPING
            
        for orig_val, target_val in mapping.items():
            mapped_mask[mask == orig_val] = target_val
            
        return mapped_mask

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        
        try:
            # OpenCV loads as BGR, convert to RGB
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Failed to read image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Masks should be loaded as grayscale
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Failed to read mask: {mask_path}")
        except Exception as e:
            # Graceful degradation: return a black image and ignore mask
            print(f"Warning: Error loading {img_path} or {mask_path} - {e}")
            image = np.zeros((*Config.IMAGE_SIZE, 3), dtype=np.uint8)
            mask = np.full(Config.IMAGE_SIZE, Config.IGNORE_INDEX, dtype=np.uint8)
            
        # Map labels
        mask = self._map_mask(mask)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        return image, mask.long()

def get_transforms(is_train=True):
    """Returns albumentations transforms for training or validation."""
    if is_train:
        return A.Compose([
            A.Resize(Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

def get_dataloaders(stage):
    """Returns train and val dataloaders for a specific stage."""
    train_dataset = VegetationDataset(
        Config.TRAIN_IMAGES, Config.TRAIN_MASKS, 
        stage=stage, transform=get_transforms(is_train=True)
    )
    val_dataset = VegetationDataset(
        Config.VAL_IMAGES, Config.VAL_MASKS, 
        stage=stage, transform=get_transforms(is_train=False)
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE, 
        shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE, 
        shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True
    )
    
    return train_loader, val_loader

import os
import torch

class Config:
    """
    Centralized configuration for the Two-Stage Vegetation Segmenter.
    Contains all hyperparameters, file paths, and class mappings.
    """
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    TRAIN_IMAGES = os.path.join(DATA_DIR, "train", "images")
    TRAIN_MASKS = os.path.join(DATA_DIR, "train", "masks")
    VAL_IMAGES = os.path.join(DATA_DIR, "val", "images")
    VAL_MASKS = os.path.join(DATA_DIR, "val", "masks")
    TEST_IMAGES = os.path.join(DATA_DIR, "test", "images")
    TEST_MASKS = os.path.join(DATA_DIR, "test", "masks")

    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    STAGE1_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "stage1_best.pth")
    STAGE2_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "stage2_best.pth")

    # Hardware settings
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True  # Enable Automatic Mixed Precision for faster training/inference

    # Training Hyperparameters
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 50
    NUM_WORKERS = 4
    # Input resolution. 256x256 helps ensure sequential <50ms inference.
    IMAGE_SIZE = (256, 256) 

    # Dataset assumptions:
    # Original mask values:
    # 0: Background/Other
    # 1: Dry Grass
    # 2: Dry Bushes
    # 3: Lush Bushes
    # 4: Trees
    # 5: Other Non-Vegetation (e.g., Sky, Roads)

    # Stage 1: Binary Segmentation (0: Non-Vegetation, 1: Vegetation)
    STAGE1_CLASSES = 2
    STAGE1_MAPPING = {
        0: 0, # Background -> Non-Veg
        1: 1, # Dry Grass -> Veg
        2: 1, # Dry Bushes -> Veg
        3: 1, # Lush Bushes -> Veg
        4: 1, # Trees -> Veg
        5: 0  # Other Non-Veg -> Non-Veg
    }

    # Stage 2: 4-Class Vegetation Segmentation 
    # (0: Dry Grass, 1: Dry Bushes, 2: Lush Bushes, 3: Trees)
    STAGE2_CLASSES = 4
    STAGE2_MAPPING = {
        1: 0, # Dry Grass
        2: 1, # Dry Bushes
        3: 2, # Lush Bushes
        4: 3, # Trees
        # Non-vegetation pixels should be ignored during Stage 2 training
        0: 255, 
        5: 255
    }

    IGNORE_INDEX = 255

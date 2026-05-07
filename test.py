import os
import time
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import cv2

from config import Config
from dataset import VegetationDataset, get_transforms
from model import MobileNetV2_UNet

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_models(device):
    """Loads both Stage 1 and Stage 2 models from checkpoints."""
    stage1_model = MobileNetV2_UNet(num_classes=Config.STAGE1_CLASSES, pretrained=False).to(device)
    stage2_model = MobileNetV2_UNet(num_classes=Config.STAGE2_CLASSES, pretrained=False).to(device)
    
    if os.path.exists(Config.STAGE1_CHECKPOINT):
        stage1_model.load_state_dict(torch.load(Config.STAGE1_CHECKPOINT, map_location=device))
        logger.info("Loaded Stage 1 model.")
    else:
        logger.warning(f"Stage 1 checkpoint not found at {Config.STAGE1_CHECKPOINT}. Using untrained weights.")
        
    if os.path.exists(Config.STAGE2_CHECKPOINT):
        stage2_model.load_state_dict(torch.load(Config.STAGE2_CHECKPOINT, map_location=device))
        logger.info("Loaded Stage 2 model.")
    else:
        logger.warning(f"Stage 2 checkpoint not found at {Config.STAGE2_CHECKPOINT}. Using untrained weights.")
        
    stage1_model.eval()
    stage2_model.eval()
    return stage1_model, stage2_model

def map_to_final_classes(stage1_preds, stage2_preds):
    """
    Combines Stage 1 and Stage 2 predictions.
    Stage 1: 0 (Non-Veg), 1 (Veg)
    Stage 2: 0 (Dry Grass), 1 (Dry Bushes), 2 (Lush Bushes), 3 (Trees)
    
    Final Mapping:
    0: Non-Veg
    1: Dry Grass
    2: Dry Bushes
    3: Lush Bushes
    4: Trees
    """
    final_preds = torch.zeros_like(stage1_preds)
    
    # Mask where stage 1 predicted vegetation
    veg_mask = (stage1_preds == 1)
    
    # Shift stage 2 predictions by 1 to map to 1-4
    stage2_shifted = stage2_preds + 1
    
    # Apply stage 2 predictions only where stage 1 predicted vegetation
    final_preds[veg_mask] = stage2_shifted[veg_mask]
    
    return final_preds

@torch.no_grad()
def evaluate_pipeline(stage1_model, stage2_model, dataloader, device):
    all_preds = []
    all_labels = []
    
    total_time_stage1 = 0.0
    total_time_stage2 = 0.0
    total_time_pipeline = 0.0
    num_images = 0
    
    logger.info("Starting sequential inference evaluation...")
    
    for images, masks in dataloader:
        images = images.to(device)
        
        batch_size = images.size(0)
        num_images += batch_size
        
        # --- Stage 1 Inference ---
        if device.type == 'cuda': torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        with torch.cuda.amp.autocast(enabled=Config.USE_AMP):
            s1_out = stage1_model(images)
            s1_preds = torch.argmax(s1_out, dim=1)
            
        if device.type == 'cuda': torch.cuda.synchronize()
        t1 = time.perf_counter()
        
        # --- Stage 2 Inference ---
        # Note: We run inference on the whole image and mask it post-inference.
        # This is often faster for fully convolutional networks than extracting variable-sized crops.
        if device.type == 'cuda': torch.cuda.synchronize()
        t2 = time.perf_counter()
        
        with torch.cuda.amp.autocast(enabled=Config.USE_AMP):
            s2_out = stage2_model(images)
            s2_preds = torch.argmax(s2_out, dim=1)
            
        if device.type == 'cuda': torch.cuda.synchronize()
        t3 = time.perf_counter()
        
        # Tracking times
        total_time_stage1 += (t1 - t0)
        total_time_stage2 += (t3 - t2)
        total_time_pipeline += (t1 - t0) + (t3 - t2)
        
        # Combine Outputs
        final_preds = map_to_final_classes(s1_preds, s2_preds)
        
        all_preds.append(final_preds.cpu().numpy())
        all_labels.append(masks.cpu().numpy())

    # Calculate average inference times
    avg_s1_time_ms = (total_time_stage1 / num_images) * 1000
    avg_s2_time_ms = (total_time_stage2 / num_images) * 1000
    avg_total_time_ms = (total_time_pipeline / num_images) * 1000
    
    logger.info("--- Inference Time Benchmarks ---")
    logger.info(f"Stage 1 Average: {avg_s1_time_ms:.2f} ms / image")
    logger.info(f"Stage 2 Average: {avg_s2_time_ms:.2f} ms / image")
    logger.info(f"Total Pipeline:  {avg_total_time_ms:.2f} ms / image")
    
    # Document tradeoff and constraints
    if avg_total_time_ms > 50:
        logger.warning("Tradeoff Note: The sequential pipeline currently exceeds the 50ms strict constraint. "
                       "To optimize further, consider using TensorRT, ONNX Runtime, or reducing Config.IMAGE_SIZE.")
    else:
        logger.info("Success: Pipeline meets the < 50ms strict inference constraint.")

    # Compute Confusion Matrix and IoU
    all_preds_flat = np.concatenate(all_preds).flatten()
    all_labels_flat = np.concatenate(all_labels).flatten()
    
    valid_mask = all_labels_flat != Config.IGNORE_INDEX
    y_pred = all_preds_flat[valid_mask]
    y_true = all_labels_flat[valid_mask]
    
    # We have 5 final classes (0 to 4)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    
    logger.info("--- Confusion Matrix ---")
    logger.info(f"\n{cm}")
    
    # Calculate IoU per class
    ious = []
    class_names = ["Non-Veg", "Dry Grass", "Dry Bushes", "Lush Bushes", "Trees"]
    for i in range(5):
        intersection = cm[i, i]
        union = cm[i, :].sum() + cm[:, i].sum() - intersection
        iou = intersection / max(union, 1) if union > 0 else 0.0
        ious.append(iou)
        logger.info(f"IoU for {class_names[i]}: {iou:.4f}")
        
    logger.info(f"Mean IoU: {np.mean(ious):.4f}")
    
    # Specific metric check for Project 10 requirement
    logger.info("--- Key Success Metrics ---")
    logger.info("Differentiating Dry Bushes (Class 2) from Lush Bushes (Class 3):")
    logger.info(f"  Dry Bushes incorrectly predicted as Lush Bushes: {cm[2, 3]}")
    logger.info(f"  Lush Bushes incorrectly predicted as Dry Bushes: {cm[3, 2]}")

class TestDataset(VegetationDataset):
    """
    A custom loader for testing that maps the raw dataset annotations 
    directly to the final 5 classes expected by the evaluation metrics,
    bypassing the stage-specific mappings used in training.
    """
    def _map_mask(self, mask):
        mapped_mask = np.full_like(mask, 0, dtype=np.int64)
        # Original: 1(DryGrass), 2(DryBushes), 3(LushBushes), 4(Trees) map directly to 1-4.
        # Original 0 and 5 map to 0 (Non-Veg), which is the default from np.full_like.
        for i in range(1, 5):
            mapped_mask[mask == i] = i
        return mapped_mask

def main():
    device = torch.device(Config.DEVICE)
    logger.info(f"Running inference on {device}")
    
    stage1, stage2 = load_models(device)
    
    test_dataset = TestDataset(
        Config.TEST_IMAGES, Config.TEST_MASKS, 
        transform=get_transforms(is_train=False)
    )
    
    # Batch size 1 is standard for strict latency benchmarks to accurately measure single-image sequential latency
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)
    
    if len(test_dataset) == 0:
        logger.error("Test dataset is empty. Please verify Config.TEST_IMAGES and Config.TEST_MASKS paths.")
        return
        
    evaluate_pipeline(stage1, stage2, test_loader, device)

if __name__ == "__main__":
    main()

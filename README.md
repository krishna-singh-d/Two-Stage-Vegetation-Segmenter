# Two-Stage Vegetation Segmenter

This project implements a hierarchical, two-stage semantic segmentation pipeline designed to first identify vegetation, and then subclassify that vegetation into specific types.

## Architecture & Strategy
- **Core Architecture**: Two sequential U-Net models with lightweight MobileNetV2 backbones.
- **Dataset Strategy**: 
  - **Stage 1**: Binary segmentation (Vegetation vs. Non-Vegetation).
  - **Stage 2**: 4-class segmentation (Dry Grass, Dry Bushes, Lush Bushes, Trees).
- **Primary Constraints**: 
  - Strict inference time constraint (< 50ms per image).
  - High precision in differentiating Dry Bushes from Lush Bushes.
- **Optimizations**: Uses PyTorch Automatic Mixed Precision (AMP) and a small input resolution (256x256) to meet the latency constraints.

## Environment Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   pip install torch torchvision numpy opencv-python albumentations scikit-learn
   ```

2. **Dataset Preparation**:
   Ensure your dataset is organized exactly like this in the root directory:
   ```text
   data/
   ├── train/
   │   ├── images/  (e.g., img_001.jpg)
   │   └── masks/   (e.g., img_001.png)
   ├── val/
   │   ├── images/
   │   └── masks/
   └── test/
       ├── images/
       └── masks/
   ```

## Training the Models

Because this is a two-stage pipeline, you must train both models. They are trained independently for maximum stability.

**Train Stage 1 (Vegetation vs. Non-Vegetation):**
```bash
python train.py --stage 1
```

**Train Stage 2 (4-Class Vegetation):**
```bash
python train.py --stage 2
```

*Note: Checkpoints will be automatically saved to the `checkpoints/` directory based on validation mIoU.*

## Inference and Evaluation

To test the sequential pipeline, measure latency, and calculate metrics (IoU & Confusion Matrix):

```bash
python test.py
```

### Inference Time Tradeoff Documentation
The primary challenge of a two-stage hierarchical model is latency, as the image must pass through two sequential neural networks. 
- **The Tradeoff**: We sacrifice the capacity of a single large model (e.g., ResNet101) for two smaller `MobileNetV2-UNet` models. This allows the first model to specialize entirely on the background/foreground separation, and the second model to specialize entirely on fine-grained texture differences (e.g., Dry vs. Lush bushes), without exceeding latency budgets.
- **Hardware Optimization**: We utilize PyTorch AMP (`torch.cuda.amp.autocast`) to perform inference in FP16, significantly accelerating the sequential bottleneck.
- **Latency Verification**: The `test.py` script uses `time.perf_counter()` to strictly measure the wall-clock time required for Stage 1, Stage 2, and the combined pipeline, ensuring adherence to the < 50ms requirement.

## File Structure
- `config.py`: Centralized configuration, hyperparameters, and label mappings.
- `dataset.py`: PyTorch `Dataset` with `albumentations` and dynamic mask mapping based on the training stage.
- `model.py`: The lightweight `MobileNetV2_UNet` architecture.
- `train.py`: The training loop with AMP and mIoU tracking.
- `test.py`: Sequential inference script with strict timing and evaluation logic.

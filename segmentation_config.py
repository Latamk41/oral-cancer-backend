
import torch

# Device configuration
DEVICE = torch.device("cpu")

# Image configuration
IMAGE_SIZE = 128
INPUT_CHANNELS = 3
OUTPUT_CHANNELS = 2

# Training configuration
BATCH_SIZE = 1
EPOCHS = 20
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

# Data loading
NUM_WORKERS = 0

# Model checkpoint directory
CHECKPOINT_DIR = r"H:\Oral_Cancer_Dataset\segmentation_checkpoints"

# Best model filename
BEST_MODEL_NAME = "best_unet_model.pth"

print("Segmentation configuration loaded")
print("Device:", DEVICE)
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)

import os
import torch


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

PLATE_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "license_plate_detector.pt"
)

CHAR_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "charmodel.pt"
)

OCR_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "nepali_ocr_model_best.pth"
)

LABEL_MAP_PATH = os.path.join(
    BASE_DIR,
    "nepali_label_map.json"
)

CAR_IMAGE_PATH = os.path.join(
    BASE_DIR,
    "car.jpg"
)


# ============================================================
# DETECTION SETTINGS
# ============================================================

PLATE_CONF = 0.50
CHAR_CONF = 0.50
MIN_OCR_CONF = 0.70

MIN_REPEATS = 3
TIME_WINDOW = 2.0


# ============================================================
# DEVICE
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

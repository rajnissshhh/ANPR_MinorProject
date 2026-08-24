import json

import streamlit as st
import torch
import torch.nn as nn

from torchvision import models, transforms
from ultralytics import YOLO

from config import (
    DEVICE,
    LABEL_MAP_PATH,
    PLATE_MODEL_PATH,
    CHAR_MODEL_PATH,
    OCR_MODEL_PATH,
)


# ============================================================
# OCR MODEL
# ============================================================

class OCRModel(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = models.resnet18(
            weights=None
        )

        self.features.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.features.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(
                512,
                256
            ),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ============================================================
# OCR TRANSFORM
# ============================================================

ocr_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5,),
        (0.5,)
    )

])


# ============================================================
# LABEL MAP
# ============================================================

@st.cache_resource
def load_label_map():

    with open(
        LABEL_MAP_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    return {
        int(k): v
        for k, v in data.items()
    }


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_all_models():

    label_map = load_label_map()

    num_classes = len(
        label_map
    )

    plate_yolo = YOLO(
        PLATE_MODEL_PATH
    )

    char_yolo = YOLO(
        CHAR_MODEL_PATH
    )

    ocr_model = OCRModel(
        num_classes
    )

    checkpoint = torch.load(
        OCR_MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(
        checkpoint,
        dict
    ):

        if "model_state_dict" in checkpoint:

            checkpoint = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:

            checkpoint = checkpoint[
                "state_dict"
            ]

    cleaned_state_dict = {}

    for key, value in checkpoint.items():

        if key.startswith(
            "module."
        ):

            key = key[7:]

        cleaned_state_dict[
            key
        ] = value

    ocr_model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    plate_yolo.to(
        DEVICE
    )

    char_yolo.to(
        DEVICE
    )

    ocr_model.to(
        DEVICE
    )

    ocr_model.eval()

    return (
        plate_yolo,
        char_yolo,
        ocr_model,
        label_map
    )

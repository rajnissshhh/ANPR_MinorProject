import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from collections import Counter

from config import (
    DEVICE,
    PLATE_CONF,
    CHAR_CONF,
    MIN_OCR_CONF,
    MIN_REPEATS,
    TIME_WINDOW,
)
from ocr.model import ocr_transform

print(f"device: {DEVICE}")
 
# OCR CHARACTER
 

def recognize_character(
    char_crop,
    ocr_model,
    label_map
):

    gray = cv2.cvtColor(
        char_crop,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    image = Image.fromarray(
        gray,
        mode="L"
    )

    tensor = ocr_transform(
        image
    )

    tensor = tensor.unsqueeze(
        0
    ).to(DEVICE)

    with torch.inference_mode():

        output = ocr_model(
            tensor
        )

        probabilities = F.softmax(
            output,
            dim=1
        )

        confidence, prediction = (
            probabilities.max(
                dim=1
            )
        )

    class_id = prediction.item()

    confidence = confidence.item()

    character = label_map.get(
        class_id,
        "?"
    )

    return (
        character,
        confidence
    )


 
# PLATE DETECTION
 

def detect_plates(plate_yolo, frame):

    results = plate_yolo(
        frame,
        conf=0.20,
        verbose=False
    )[0]

    boxes = []

    for box in results.boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        w = x2 - x1
        h = y2 - y1

        # Reject extremely tiny false detections
        if w < 30 or h < 15:
            continue

        boxes.append(
            (
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            )
        )

    return boxes

 
# CHARACTER DETECTION
 

def detect_chars(
    char_yolo,
    plate_crop
):

    results = char_yolo(
        plate_crop,
        conf=CHAR_CONF,
        verbose=False
    )[0]

    boxes = []

    for box in results.boxes:

        x1, y1, x2, y2 = (
            box.xyxy[0].tolist()
        )

        boxes.append(
            (
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            )
        )

    if not boxes:

        return []

    heights = [
        box[3] - box[1]
        for box in boxes
    ]

    median_height = np.median(
        heights
    )

    row_threshold = (
        median_height * 0.5
    )

    boxes = sorted(
        boxes,
        key=lambda b:
        (b[1] + b[3]) / 2
    )

    rows = []

    current_row = [
        boxes[0]
    ]

    for box in boxes[1:]:

        previous_center = (
            current_row[-1][1]
            +
            current_row[-1][3]
        ) / 2

        current_center = (
            box[1]
            +
            box[3]
        ) / 2

        if abs(
            current_center
            -
            previous_center
        ) <= row_threshold:

            current_row.append(
                box
            )

        else:

            rows.append(
                sorted(
                    current_row,
                    key=lambda b: b[0]
                )
            )

            current_row = [
                box
            ]

    rows.append(
        sorted(
            current_row,
            key=lambda b: b[0]
        )
    )

    ordered_boxes = []

    for row in rows:

        ordered_boxes.extend(
            row
        )

    return ordered_boxes


 
# VALID PLATE
 

def is_valid_plate(
    text
):

    if not text:

        return False

    text = (
        text
        .strip()
        .replace(" ", "")
    )

    return len(text) in (
        6,
        7,
        8
    )


 
# SHARPNESS SCORE
 

def sharpness_score(crop):
    """
    Compute Laplacian variance as a proxy for
    image sharpness.  Higher = sharper.
    """

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )


 
# PROCESS FRAME
 

def process_frame(
    frame,
    plate_yolo,
    char_yolo,
    ocr_model,
    label_map
):
    """
    Returns a list of dicts, one per detected plate:

        {
            "plate":      str,
            "confidence": float,
            "box":        (px1, py1, px2, py2),  # in frame coords
            "crop":       np.ndarray,             # BGR plate crop
            "sharpness":  float,
        }
    """

    detected_plates = []

    plate_boxes = detect_plates(
        plate_yolo,
        frame
    )

    frame_height, frame_width = (
        frame.shape[:2]
    )

    for plate_box in plate_boxes:

        px1, py1, px2, py2 = (
            plate_box
        )

        px1 = max(
            0,
            min(
                px1,
                frame_width - 1
            )
        )

        px2 = max(
            0,
            min(
                px2,
                frame_width
            )
        )

        py1 = max(
            0,
            min(
                py1,
                frame_height - 1
            )
        )

        py2 = max(
            0,
            min(
                py2,
                frame_height
            )
        )

        if (
            px2 <= px1
            or
            py2 <= py1
        ):

            continue

        plate_crop = frame[
            py1:py2,
            px1:px2
        ]

        if plate_crop.size == 0:

            continue

        char_boxes = detect_chars(
            char_yolo,
            plate_crop
        )

        if not char_boxes:

            continue

        characters = []

        confidences = []

        plate_height, plate_width = (
            plate_crop.shape[:2]
        )

        for box in char_boxes:

            cx1, cy1, cx2, cy2 = box

            cx1 = max(
                0,
                min(
                    cx1,
                    plate_width - 1
                )
            )

            cx2 = max(
                0,
                min(
                    cx2,
                    plate_width
                )
            )

            cy1 = max(
                0,
                min(
                    cy1,
                    plate_height - 1
                )
            )

            cy2 = max(
                0,
                min(
                    cy2,
                    plate_height
                )
            )

            if (
                cx2 <= cx1
                or
                cy2 <= cy1
            ):

                continue

            char_crop = plate_crop[
                cy1:cy2,
                cx1:cx2
            ]

            if char_crop.size == 0:

                continue

            character, confidence = (
                recognize_character(
                    char_crop,
                    ocr_model,
                    label_map
                )
            )

            if character == "?":

                continue

            characters.append(
                character
            )

            confidences.append(
                confidence
            )

        if not characters:

            continue

        plate_text = "".join(
            characters
        )

        # ONLY 6, 7 OR 8 CHARACTERS

        if not is_valid_plate(
            plate_text
        ):

            continue

        if not confidences:

            continue

        average_confidence = float(
            np.mean(
                confidences
            )
        )

        if (
            average_confidence
            <
            MIN_OCR_CONF
        ):

            continue

        detected_plates.append(
            {
                "plate":
                    plate_text,

                "confidence":
                    average_confidence,

                "box":
                    (px1, py1, px2, py2),

                "crop":
                    plate_crop.copy(),

                "sharpness":
                    sharpness_score(plate_crop),
            }
        )

    return detected_plates


 
# TEMPORAL FILTER
 

def get_stable_plates(
    detections
):
    """
    Accept raw detections list where each entry has:
        timestamp, plate, confidence, crop, sharpness

    Returns stable (confirmed) plates with:
        plate, timestamp, confidence, crop, sharpness
    """

    if not detections:

        return []

    detections = sorted(
        detections,
        key=lambda x:
        x["timestamp"]
    )

    stable_results = []

    i = 0

    while i < len(
        detections
    ):

        start_time = (
            detections[i][
                "timestamp"
            ]
        )

        window = []

        j = i

        while j < len(
            detections
        ):

            if (
                detections[j][
                    "timestamp"
                ]
                -
                start_time
            ) > TIME_WINDOW:

                break

            window.append(
                detections[j]
            )

            j += 1

        counts = Counter(
            d["plate"]
            for d in window
        )

        if counts:

            best_plate, count = (
                counts.most_common(1)[0]
            )

            if count >= MIN_REPEATS:

                matching = [
                    d
                    for d in window
                    if d["plate"]
                    ==
                    best_plate
                ]

                avg_conf = float(
                    np.mean(
                        [
                            d[
                                "confidence"
                            ]
                            for d in matching
                        ]
                    )
                )

                # Pick sharpest crop

                best_entry = max(
                    matching,
                    key=lambda d:
                    d.get("sharpness", 0.0)
                )

                first = matching[0]

                duplicate = False

                for old in stable_results:

                    if (
                        old["plate"]
                        ==
                        best_plate
                    ):

                        if abs(
                            old["timestamp"]
                            -
                            first["timestamp"]
                        ) < TIME_WINDOW:

                            duplicate = True

                            break

                if not duplicate:

                    stable_results.append(
                        {
                            "plate":
                                best_plate,

                            "timestamp":
                                first[
                                    "timestamp"
                                ],

                            "confidence":
                                avg_conf,

                            "crop":
                                best_entry.get(
                                    "crop"
                                ),

                            "sharpness":
                                best_entry.get(
                                    "sharpness",
                                    0.0
                                ),
                        }
                    )

                i = j

                continue

        i += 1

    return stable_results

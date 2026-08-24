import os
import tempfile

import cv2
import numpy as np
import pandas as pd

from datetime import timedelta

from config import PLATE_IMAGES_DIR
from db import save_detection_to_db, get_all_detections
from detection.pipeline import process_frame, get_stable_plates
from detection.tracker import VehicleTracker


# ============================================================
# ENSURE PLATE IMAGES DIRECTORY EXISTS
# ============================================================

os.makedirs(PLATE_IMAGES_DIR, exist_ok=True)


# ============================================================
# VIDEO TIMESTAMP
# ============================================================

def format_video_timestamp(
    seconds
):

    minutes = int(
        seconds // 60
    )

    remaining_seconds = (
        seconds
        -
        minutes * 60
    )

    return (
        f"{minutes:02d}:"
        f"{remaining_seconds:05.2f}"
    )


# ============================================================
# SAVE PLATE CROP
# ============================================================

def save_plate_image(
    crop,
    plate_text,
    timestamp
):
    """
    Save the best-quality plate crop to PLATE_IMAGES_DIR.

    Filename: {plate_text}_{timestamp_ms}.jpg

    Returns the absolute path of the saved file, or None on
    failure.
    """

    if crop is None or crop.size == 0:

        return None

    # Upscale small crops for readability

    h, w = crop.shape[:2]

    scale = max(
        1,
        int(
            min(
                200 / max(h, 1),
                400 / max(w, 1)
            )
        )
    )

    if scale > 1:

        crop = cv2.resize(
            crop,
            (w * scale, h * scale),
            interpolation=cv2.INTER_CUBIC
        )

    ts_ms = int(timestamp * 1000)

    safe_plate = "".join(
        c if c.isalnum() else "_"
        for c in plate_text
    )

    filename = (
        f"{safe_plate}_{ts_ms}.jpg"
    )

    save_path = os.path.join(
        PLATE_IMAGES_DIR,
        filename
    )

    cv2.imwrite(
        save_path,
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    return save_path


# ============================================================
# PROCESS VIDEO
# ============================================================

def process_video(
    video_path,
    frame_skip,
    models_tuple,
    progress_queue=None,
    video_index=0
):

    (
        plate_yolo,
        char_yolo,
        ocr_model,
        label_map
    ) = models_tuple

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:

        fps = 30

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    tracker = VehicleTracker()

    raw_detections = []

    frame_number = 0

    while True:

        ret, frame = cap.read()

        if not ret:

            break

        frame_number += 1

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        if progress_queue is not None:

            progress_queue.put(
                {
                    "type":
                        "frame",

                    "video":
                        video_index,

                    "frame":
                        frame_number,

                    "total_frames":
                        total_frames
                }
            )

        # ----------------------------------------------------
        # FRAME SKIP
        # ----------------------------------------------------

        if (
            frame_number % frame_skip
            != 0
        ):

            continue

        timestamp = (
            (frame_number - 1)
            /
            fps
        )

        detections = process_frame(
            frame,
            plate_yolo,
            char_yolo,
            ocr_model,
            label_map
        )

        # ----------------------------------------------------
        # VEHICLE TRACKING — assign track_id to each box
        # ----------------------------------------------------

        boxes = [
            d["box"]
            for d in detections
        ]

        track_ids = tracker.update(
            boxes,
            frame_number
        )

        for detection, track_id in zip(
            detections,
            track_ids
        ):

            raw_detections.append(
                {
                    "frame":
                        frame_number,

                    "timestamp":
                        timestamp,

                    "plate":
                        detection["plate"],

                    "confidence":
                        detection["confidence"],

                    "crop":
                        detection["crop"],

                    "sharpness":
                        detection["sharpness"],

                    "track_id":
                        track_id,
                }
            )

    cap.release()

    if progress_queue is not None:

        progress_queue.put(
            {
                "type":
                    "done",

                "video":
                    video_index
            }
        )

    # --------------------------------------------------------
    # Per-track stable plate selection
    # --------------------------------------------------------

    stable = _get_stable_plates_per_track(
        raw_detections
    )

    # --------------------------------------------------------
    # Save best crop image for each confirmed plate
    # --------------------------------------------------------

    for entry in stable:

        path = save_plate_image(
            entry.get("crop"),
            entry["plate"],
            entry["timestamp"]
        )

        entry["plate_image_path"] = path

    return stable


# ============================================================
# PER-TRACK STABLE PLATE SELECTION
# ============================================================

def _get_stable_plates_per_track(
    raw_detections
):
    """
    Group raw detections by track_id.

    For each track:
      1. Collect every (plate_text, sharpness, crop, confidence)
         reading regardless of temporal windows — we want the
         single globally best reading for the vehicle.
      2. Pick the most-frequent plate text as the authoritative
         reading (majority vote).
      3. Among all frames that produced that text, keep the one
         with the highest sharpness score.

    Finally deduplicate across tracks: if two tracks resolved to
    the same plate text, keep only the sharper one.
    """

    from collections import Counter
    from config import MIN_REPEATS

    # --------------------------------------------------------
    # Group detections by track
    # --------------------------------------------------------

    tracks = {}

    for d in raw_detections:

        tid = d["track_id"]

        if tid not in tracks:

            tracks[tid] = []

        tracks[tid].append(d)

    # --------------------------------------------------------
    # One best result per track
    # --------------------------------------------------------

    track_best = {}  # track_id -> single best entry

    for tid, dets in tracks.items():

        if len(dets) < MIN_REPEATS:

            # Not enough readings to be confident
            continue

        counts = Counter(
            d["plate"] for d in dets
        )

        best_plate, count = counts.most_common(1)[0]

        if count < MIN_REPEATS:

            continue

        # Among all frames for this plate text, pick
        # the one with the highest sharpness

        candidates = [
            d for d in dets
            if d["plate"] == best_plate
        ]

        best = max(
            candidates,
            key=lambda d: d.get("sharpness", 0.0)
        )

        avg_conf = float(
            sum(
                d["confidence"]
                for d in candidates
            )
            /
            len(candidates)
        )

        track_best[tid] = {
            "plate":      best_plate,
            "timestamp":  best["timestamp"],
            "confidence": avg_conf,
            "crop":       best.get("crop"),
            "sharpness":  best.get("sharpness", 0.0),
        }

    # --------------------------------------------------------
    # Deduplicate across tracks by plate text:
    # keep the sharper entry when two tracks agree on text
    # --------------------------------------------------------

    final = {}  # plate_text -> best entry

    for entry in track_best.values():

        plate = entry["plate"]

        if plate not in final:

            final[plate] = entry

        elif (
            entry["sharpness"]
            >
            final[plate]["sharpness"]
        ):

            final[plate] = entry

    return list(final.values())


# ============================================================
# MULTI VIDEO WORKER
# ============================================================

def process_video_worker(
    video_info,
    frame_skip,
    models_tuple,
    progress_queue
):

    video = video_info[
        "video"
    ]

    location = video_info[
        "location"
    ]

    capture_datetime = video_info[
        "capture_datetime"
    ]

    video_index = video_info[
        "video_index"
    ]

    suffix = os.path.splitext(
        video.name
    )[1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp:

        temp.write(
            video.getvalue()
        )

        temp_path = temp.name

    try:

        results = process_video(
            temp_path,
            frame_skip,
            models_tuple,
            progress_queue,
            video_index
        )

        final_results = []

        for result in results:

            video_seconds = result[
                "timestamp"
            ]

            actual_datetime = (
                capture_datetime
                +
                timedelta(
                    seconds=video_seconds
                )
            )

            final_results.append(
                {
                    "Vehicle":
                        result[
                            "plate"
                        ],

                    "Location":
                        location,

                    "Video":
                        video.name,

                    "Video Number":
                        video_index,

                    "Video Timestamp":
                        format_video_timestamp(
                            video_seconds
                        ),

                    "Detected Date":
                        actual_datetime.strftime(
                            "%Y-%m-%d"
                        ),

                    "Detected Time":
                        actual_datetime.strftime(
                            "%H:%M:%S"
                        ),

                    "Detection DateTime":
                        actual_datetime,

                    "Confidence":
                        result[
                            "confidence"
                        ],

                    "PlateImagePath":
                        result.get(
                            "plate_image_path"
                        ),
                }
            )

        return {
            "video_index":
                video_index,

            "video_name":
                video.name,

            "results":
                final_results,

            "error":
                None
        }

    except Exception as e:

        progress_queue.put(
            {
                "type":
                    "error",

                "video":
                    video_index,

                "error":
                    str(e)
            }
        )

        return {
            "video_index":
                video_index,

            "video_name":
                video.name,

            "results":
                [],

            "error":
                str(e)
        }

    finally:

        if os.path.exists(
            temp_path
        ):

            os.remove(
                temp_path
            )


# ============================================================
# SAVE RESULTS TO DATABASE
# ============================================================

def save_results_to_database(
    results
):

    for result in results:

        save_detection_to_db(

            number_plate=result[
                "Vehicle"
            ],

            location=result[
                "Location"
            ],

            detection_date=result[
                "Detected Date"
            ],

            detection_time=result[
                "Detected Time"
            ],

            plate_image_path=result.get(
                "PlateImagePath"
            ),
        )


# ============================================================
# DATABASE DATAFRAME
# ============================================================

def database_dataframe():

    rows = get_all_detections()

    if not rows:

        return pd.DataFrame(
            columns=[
                "ID",
                "Vehicle",
                "Location",
                "Detected Date",
                "Detected Time",
                "PlateImagePath",
            ]
        )

    return pd.DataFrame(
        rows,
        columns=[
            "ID",
            "Vehicle",
            "Location",
            "Detected Date",
            "Detected Time",
            "PlateImagePath",
        ]
    )

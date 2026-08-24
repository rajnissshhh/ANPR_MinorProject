import os
import tempfile

import cv2
import pandas as pd

from datetime import timedelta

from db import save_detection_to_db, get_all_detections
from detection.pipeline import process_frame, get_stable_plates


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

        for detection in detections:

            raw_detections.append(
                {
                    "frame":
                        frame_number,

                    "timestamp":
                        timestamp,

                    "plate":
                        detection[
                            "plate"
                        ],

                    "confidence":
                        detection[
                            "confidence"
                        ]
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

    return get_stable_plates(
        raw_detections
    )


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
                        ]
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
            ]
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
                "Detected Time"
            ]
        )

    return pd.DataFrame(
        rows,
        columns=[
            "ID",
            "Vehicle",
            "Location",
            "Detected Date",
            "Detected Time"
        ]
    )

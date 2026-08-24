import os
import queue
import tempfile
import threading
import time

import cv2
import pandas as pd
import streamlit as st

from datetime import datetime, timedelta

from db import save_detection_to_db
from ocr.model import load_all_models
from video.processor import (
    process_video,
    format_video_timestamp,
)


# ============================================================
# SINGLE VIDEO MODE
# ============================================================

def single_video_mode():

    st.header(
        "🎥 Single Video ANPR"
    )

    col1, col2 = st.columns(
        2
    )

    with col1:

        uploaded_video = st.file_uploader(
            "Upload vehicle video",

            type=[
                "mp4",
                "avi",
                "mov",
                "mkv"
            ],

            key="single_video"
        )

    with col2:

        frame_skip = st.slider(
            "Process every Nth frame",

            1,
            10,
            3,

            key="single_skip"
        )

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    if uploaded_video:

        st.video(
            uploaded_video
        )

        st.subheader(
            "📍 Video Metadata"
        )

        col1, col2, col3 = st.columns(
            3
        )

        with col1:

            location = st.text_input(
                "Location *",

                placeholder="e.g. Itahari Main Road",

                key="single_location"
            )

        with col2:

            capture_date = st.date_input(
                "Recording Date *",

                value=datetime.now().date(),

                key="single_date"
            )

        with col3:

            capture_time = st.time_input(
                "Recording Time *",

                value=datetime.now().time().replace(
                    second=0,
                    microsecond=0
                ),

                key="single_time"
            )

        # ----------------------------------------------------
        # METADATA VALIDATION
        # ----------------------------------------------------

        metadata_valid = (
            bool(
                location.strip()
            )
            and
            capture_date is not None
            and
            capture_time is not None
        )

        if not metadata_valid:

            st.warning(
                "⚠️ Please enter Location, "
                "Recording Date and Recording Time "
                "before processing the video."
            )

        # ----------------------------------------------------
        # PROCESS BUTTON
        # ----------------------------------------------------

        if st.button(
            "🚗 Detect Number Plates",

            type="primary",

            disabled=not metadata_valid,

            use_container_width=True
        ):

            with st.spinner(
                "Loading models..."
            ):

                models_tuple = (
                    load_all_models()
                )

            suffix = os.path.splitext(
                uploaded_video.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp.write(
                    uploaded_video.getvalue()
                )

                temp_path = temp.name

            progress = st.progress(
                0
            )

            progress_text = st.empty()

            try:

                cap = cv2.VideoCapture(
                    temp_path
                )

                total_frames = int(
                    cap.get(
                        cv2.CAP_PROP_FRAME_COUNT
                    )
                )

                cap.release()

                if total_frames <= 0:

                    total_frames = 1

                progress_queue = queue.Queue()

                result_holder = {}

                def worker():

                    try:

                        result_holder[
                            "results"
                        ] = process_video(
                            temp_path,
                            frame_skip,
                            models_tuple,
                            progress_queue,
                            1
                        )

                    except Exception as e:

                        result_holder[
                            "error"
                        ] = str(e)

                thread = threading.Thread(
                    target=worker
                )

                thread.start()

                while thread.is_alive():

                    try:

                        while True:

                            message = (
                                progress_queue.get_nowait()
                            )

                            if (
                                message[
                                    "type"
                                ]
                                ==
                                "frame"
                            ):

                                frame_no = message[
                                    "frame"
                                ]

                                total = message[
                                    "total_frames"
                                ]

                                percent = int(
                                    frame_no
                                    /
                                    max(
                                        total,
                                        1
                                    )
                                    *
                                    100
                                )

                                percent = min(
                                    percent,
                                    99
                                )

                                progress.progress(
                                    percent
                                )

                                progress_text.write(
                                    f"Processing video... "
                                    f"{percent}%"
                                )

                    except queue.Empty:

                        pass

                    time.sleep(
                        0.05
                    )

                thread.join()

                progress.progress(
                    100
                )

                progress_text.write(
                    "Processing complete — 100%"
                )

                if "error" in result_holder:

                    st.error(
                        result_holder[
                            "error"
                        ]
                    )

                else:

                    results = result_holder.get(
                        "results",
                        []
                    )

                    if not results:

                        st.warning(
                            "No stable 6/7/8-character "
                            "number plate detected."
                        )

                    else:

                        output = []

                        capture_datetime = (
                            datetime.combine(
                                capture_date,
                                capture_time
                            )
                        )

                        database_results = []

                        for result in results:

                            actual_datetime = (
                                capture_datetime
                                +
                                timedelta(
                                    seconds=
                                    result[
                                        "timestamp"
                                    ]
                                )
                            )

                            detected_date = (
                                actual_datetime.strftime(
                                    "%Y-%m-%d"
                                )
                            )

                            detected_time = (
                                actual_datetime.strftime(
                                    "%H:%M:%S"
                                )
                            )

                            # --------------------------------
                            # SAVE TO DATABASE
                            # --------------------------------

                            save_detection_to_db(

                                number_plate=result[
                                    "plate"
                                ],

                                location=location.strip(),

                                detection_date=
                                    detected_date,

                                detection_time=
                                    detected_time,

                                plate_image_path=result.get(
                                    "plate_image_path"
                                ),
                            )

                            database_results.append(
                                {
                                    "Vehicle":
                                        result[
                                            "plate"
                                        ],

                                    "Location":
                                        location.strip(),

                                    "Detected Date":
                                        detected_date,

                                    "Detected Time":
                                        detected_time,

                                    "Video Timestamp":
                                        format_video_timestamp(
                                            result[
                                                "timestamp"
                                            ]
                                        ),

                                    "Confidence":
                                        result[
                                            "confidence"
                                        ]
                                }
                            )

                            output.append(
                                {
                                    "Number Plate":
                                        result[
                                            "plate"
                                        ],

                                    "Timestamp":
                                        format_video_timestamp(
                                            result[
                                                "timestamp"
                                            ]
                                        ),

                                    "Detected Date":
                                        detected_date,

                                    "Detected Time":
                                        detected_time,

                                    "Confidence":
                                        f"{result['confidence']:.2%}",

                                    "_image_path":
                                        result.get(
                                            "plate_image_path"
                                        ),
                                }
                            )

                        st.success(
                            f"{len(results)} detection(s) "
                            "saved to SQLite database."
                        )

                        # --------------------------------
                        # SHOW RESULTS WITH THUMBNAILS
                        # --------------------------------

                        for row in output:

                            with st.container():

                                img_path = row.pop(
                                    "_image_path",
                                    None
                                )

                                cols = st.columns(
                                    [1, 4]
                                )

                                with cols[0]:

                                    if (
                                        img_path
                                        and
                                        os.path.exists(
                                            img_path
                                        )
                                    ):

                                        st.image(
                                            img_path,
                                            caption=row[
                                                "Number Plate"
                                            ],
                                            use_container_width=True
                                        )

                                    else:

                                        st.write("🚗")

                                with cols[1]:

                                    st.write(
                                        f"**Plate:** {row['Number Plate']}"
                                    )

                                    st.write(
                                        f"**Timestamp:** {row['Timestamp']}"
                                    )

                                    st.write(
                                        f"**Date:** {row['Detected Date']} "
                                        f"| **Time:** {row['Detected Time']}"
                                    )

                                    st.write(
                                        f"**Confidence:** {row['Confidence']}"
                                    )

                                st.divider()

            except Exception as e:

                st.error(
                    f"Error: {e}"
                )

            finally:

                if os.path.exists(
                    temp_path
                ):

                    os.remove(
                        temp_path
                    )

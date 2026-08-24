import os
import queue
import tempfile
import time

import cv2
import streamlit as st

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from ocr.model import load_all_models
from video.processor import (
    process_video_worker,
    save_results_to_database,
)
from ui.database_page import display_database_and_graph


# ============================================================
# MULTI VIDEO MODE
# ============================================================

def multi_video_mode():

    st.header(
        "📍 Multi-Video Vehicle Tracking"
    )

    st.info(
        "Upload up to 6 videos. "
        "Every video must have location, "
        "recording date and recording time."
    )

    # ========================================================
    # SETTINGS
    # ========================================================

    col1, col2 = st.columns(
        2
    )

    with col1:

        frame_skip = st.slider(
            "Process every Nth frame",

            1,
            10,
            3,

            key="multi_skip"
        )

    with col2:

        max_threads = st.slider(
            "Videos processed simultaneously",

            1,
            6,
            3,

            key="multi_threads"
        )

    # ========================================================
    # UPLOAD
    # ========================================================

    uploaded_videos = st.file_uploader(
        "Upload up to 6 videos",

        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ],

        accept_multiple_files=True,

        key="multi_videos"
    )

    if not uploaded_videos:

        st.warning(
            "Please upload videos first."
        )

        return

    if len(
        uploaded_videos
    ) > 6:

        st.error(
            "Maximum 6 videos are allowed."
        )

        uploaded_videos = (
            uploaded_videos[:6]
        )

    st.success(
        f"{len(uploaded_videos)} "
        f"video(s) selected."
    )

    # ========================================================
    # VIDEO INFORMATION
    # ========================================================

    video_information = []

    metadata_complete = True

    for i, video in enumerate(
        uploaded_videos
    ):

        st.markdown(
            f"### 📹 Video {i + 1}"
        )

        st.write(
            f"**File:** `{video.name}`"
        )

        col1, col2, col3 = st.columns(
            3
        )

        with col1:

            location = st.text_input(
                "Location *",

                placeholder="e.g. Itahari Main Road",

                key=f"multi_location_{i}"
            )

        with col2:

            capture_date = st.date_input(
                "Recording Date *",

                value=datetime.now().date(),

                key=f"multi_date_{i}"
            )

        with col3:

            capture_time = st.time_input(
                "Recording Time *",

                value=datetime.now().time().replace(
                    second=0,
                    microsecond=0
                ),

                key=f"multi_time_{i}"
            )

        if not location.strip():

            metadata_complete = False

            st.warning(
                f"Location for Video {i + 1} "
                "is required."
            )

        if capture_date is None:

            metadata_complete = False

        if capture_time is None:

            metadata_complete = False

        capture_datetime = datetime.combine(
            capture_date,
            capture_time
        )

        video_information.append(
            {
                "video":
                    video,

                "location":
                    location.strip(),

                "capture_datetime":
                    capture_datetime,

                "video_index":
                    i + 1
            }
        )

        st.divider()

    # ========================================================
    # BLOCK PROCESSING WITHOUT METADATA
    # ========================================================

    if not metadata_complete:

        st.error(
            "❌ Complete metadata for ALL videos "
            "before processing."
        )

        return

    # ========================================================
    # PROCESS
    # ========================================================

    if st.button(
        "🚗 Process All Videos",

        type="primary",

        use_container_width=True,

        key="process_multi"
    ):

        # ----------------------------------------------------
        # LOAD MODELS
        # ----------------------------------------------------

        with st.spinner(
            "Loading ANPR models..."
        ):

            models_tuple = (
                load_all_models()
            )

        # ====================================================
        # PROGRESS
        # ====================================================

        st.subheader(
            "⚡ Processing Videos"
        )

        progress_bar = st.progress(
            0
        )

        progress_text = st.empty()

        status_text = st.empty()

        progress_queue = queue.Queue()

        # ----------------------------------------------------
        # Frame counts
        # ----------------------------------------------------

        video_frame_counts = {}

        total_frames_all = 0

        for info in video_information:

            suffix = os.path.splitext(
                info[
                    "video"
                ].name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp.write(
                    info[
                        "video"
                    ].getvalue()
                )

                temp_path = temp.name

            try:

                cap = cv2.VideoCapture(
                    temp_path
                )

                frame_count = int(
                    cap.get(
                        cv2.CAP_PROP_FRAME_COUNT
                    )
                )

                cap.release()

            finally:

                if os.path.exists(
                    temp_path
                ):

                    os.remove(
                        temp_path
                    )

            if frame_count <= 0:

                frame_count = 1

            video_frame_counts[
                info[
                    "video_index"
                ]
            ] = frame_count

            total_frames_all += (
                frame_count
            )

        if total_frames_all <= 0:

            total_frames_all = 1

        # ----------------------------------------------------
        # Progress tracking
        # ----------------------------------------------------

        frame_progress = {
            i: 0
            for i in video_frame_counts
        }

        completed_videos = set()

        all_results = []

        # ====================================================
        # THREAD POOL
        # ====================================================

        with ThreadPoolExecutor(
            max_workers=min(
                max_threads,
                len(video_information)
            )
        ) as executor:

            futures = {}

            for info in video_information:

                future = executor.submit(
                    process_video_worker,

                    info,

                    frame_skip,

                    models_tuple,

                    progress_queue
                )

                futures[
                    future
                ] = info[
                    "video_index"
                ]

            finished_futures = set()

            while len(
                finished_futures
            ) < len(
                futures
            ):

                # --------------------------------------------
                # READ PROGRESS
                # --------------------------------------------

                try:

                    while True:

                        message = (
                            progress_queue.get_nowait()
                        )

                        message_type = message[
                            "type"
                        ]

                        video_index = message[
                            "video"
                        ]

                        if (
                            message_type
                            ==
                            "frame"
                        ):

                            frame_progress[
                                video_index
                            ] = message[
                                "frame"
                            ]

                        elif (
                            message_type
                            ==
                            "done"
                        ):

                            completed_videos.add(
                                video_index
                            )

                        elif (
                            message_type
                            ==
                            "error"
                        ):

                            st.error(
                                f"Video "
                                f"{video_index}: "
                                f"{message['error']}"
                            )

                except queue.Empty:

                    pass

                # --------------------------------------------
                # CHECK FUTURES
                # --------------------------------------------

                for future, video_index in futures.items():

                    if future.done():

                        if future not in finished_futures:

                            finished_futures.add(
                                future
                            )

                            try:

                                result = (
                                    future.result()
                                )

                                if (
                                    result[
                                        "error"
                                    ]
                                    is None
                                ):

                                    all_results.extend(
                                        result[
                                            "results"
                                        ]
                                    )

                            except Exception as e:

                                st.error(
                                    f"Video "
                                    f"{video_index}: "
                                    f"{e}"
                                )

                # --------------------------------------------
                # CALCULATE REAL FRAME PROGRESS
                # --------------------------------------------

                processed_frames = sum(
                    frame_progress.values()
                )

                percentage = int(
                    processed_frames
                    /
                    total_frames_all
                    *
                    100
                )

                if (
                    len(finished_futures)
                    ==
                    len(futures)
                ):

                    percentage = 100

                else:

                    percentage = min(
                        percentage,
                        99
                    )

                progress_bar.progress(
                    percentage
                )

                progress_text.markdown(
                    f"**Processing: "
                    f"{percentage}%**"
                )

                status_text.write(
                    f"Completed "
                    f"{len(completed_videos)} "
                    f"of "
                    f"{len(video_information)} "
                    f"videos"
                )

                time.sleep(
                    0.05
                )

        # ====================================================
        # SAVE TO DATABASE
        # ====================================================

        if all_results:

            save_results_to_database(
                all_results
            )

        # ====================================================
        # COMPLETE
        # ====================================================

        progress_bar.progress(
            100
        )

        progress_text.markdown(
            "**Processing: 100% — Complete ✓**"
        )

        status_text.success(
            "All videos processed successfully."
        )

        # ----------------------------------------------------
        # Store latest results only as convenience
        # Database remains permanent source.
        # ----------------------------------------------------

        st.session_state[
            "last_multi_results"
        ] = all_results

        st.success(
            f"{len(all_results)} detection(s) "
            "saved to SQLite database."
        )

        # ====================================================
        # SHOW PLATE THUMBNAILS — grouped by video
        # ====================================================

        if all_results:

            # Group results by video number (preserves
            # upload order)

            from collections import defaultdict

            by_video = defaultdict(list)

            for result in all_results:

                by_video[
                    result["Video Number"]
                ].append(result)

            st.subheader(
                "🏷️ Detected Plates by Video"
            )

            for video_num in sorted(
                by_video.keys()
            ):

                group = by_video[video_num]

                # Use the filename from the first entry

                video_name = group[0]["Video"]

                location = group[0]["Location"]

                label = (
                    f"📹 Video {video_num} — "
                    f"{video_name}  "
                    f"({len(group)} plate(s) detected)"
                )

                with st.expander(
                    label,
                    expanded=True
                ):

                    st.caption(
                        f"📍 Location: **{location}**  "
                        f"| Date: **{group[0]['Detected Date']}**"
                    )

                    for result in group:

                        img_path = result.get(
                            "PlateImagePath"
                        )

                        with st.container():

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
                                        caption=result[
                                            "Vehicle"
                                        ],
                                        use_container_width=True
                                    )

                                else:

                                    st.write("🚗")

                            with cols[1]:

                                st.write(
                                    f"**Plate:** {result['Vehicle']}"
                                )

                                st.write(
                                    f"**Video Timestamp:** "
                                    f"{result['Video Timestamp']}"
                                )

                                st.write(
                                    f"**Detected:** "
                                    f"{result['Detected Date']} "
                                    f"{result['Detected Time']}"
                                )

                                st.write(
                                    f"**Confidence:** "
                                    f"{result['Confidence']:.2%}"
                                )

                        st.divider()

    # ========================================================
    # LOAD DATABASE FOR GRAPH
    # ========================================================

    display_database_and_graph()

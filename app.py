import streamlit as st

from db import init_database
from ui.single_video import single_video_mode
from ui.multi_video import multi_video_mode
from ui.database_page import database_mode


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Nepali ANPR System",
    page_icon="🚘",
    layout="wide"
)


# ============================================================
# INITIALIZE DATABASE
# ============================================================

init_database()


# ============================================================
# HEADER
# ============================================================

st.title(
    "🚘 Nepali Vehicle ANPR System"
)

st.caption(
    "YOLOv8 Plate Detection • "
    "YOLOv8 Character Detection • "
    "CNN OCR • SQLite Vehicle Tracking"
)


# ============================================================
# NAVIGATION
# ============================================================

mode = st.radio(
    "Select Mode",

    [
        "🎥 Single Video",
        "📍 6-Video Multi-Location",
        "🗄️ Database"
    ],

    horizontal=True
)


# ============================================================
# RUN MODE
# ============================================================

if mode == "🎥 Single Video":

    single_video_mode()

elif mode == "📍 6-Video Multi-Location":

    multi_video_mode()

else:

    database_mode()
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from PIL import Image

from config import CAR_IMAGE_PATH
from db import clear_database, delete_detection
from video.processor import database_dataframe


# ============================================================
# CREATE VEHICLE MOVEMENT GRAPH
# ============================================================

def create_vehicle_network_graph(
    df
):

    if df.empty:

        return None

    graph_df = df.copy()

    graph_df[
        "Detection DateTime"
    ] = pd.to_datetime(
        graph_df[
            "Detected Date"
        ].astype(str)
        +
        " "
        +
        graph_df[
            "Detected Time"
        ].astype(str)
    )

    graph_df = graph_df.sort_values(
        [
            "Vehicle",
            "Detection DateTime"
        ]
    )

    # --------------------------------------------------------
    # LOAD CAR IMAGE
    # --------------------------------------------------------

    car_image = None

    car_image_exists = os.path.exists(
        CAR_IMAGE_PATH
    )

    if car_image_exists:

        try:

            car_image = Image.open(
                CAR_IMAGE_PATH
            ).convert(
                "RGBA"
            )

        except Exception:

            car_image_exists = False

    # --------------------------------------------------------
    # GROUP VEHICLES
    # --------------------------------------------------------

    vehicle_groups = []

    for vehicle, vehicle_df in (
        graph_df.groupby(
            "Vehicle"
        )
    ):

        vehicle_df = vehicle_df.sort_values(
            "Detection DateTime"
        )

        events = []

        previous_location = None

        for _, row in vehicle_df.iterrows():

            current_location = str(
                row[
                    "Location"
                ]
            )

            if (
                current_location
                ==
                previous_location
            ):

                continue

            events.append(
                row
            )

            previous_location = (
                current_location
            )

        if events:

            vehicle_groups.append(
                (
                    vehicle,
                    events
                )
            )

    if not vehicle_groups:

        return None

    fig = go.Figure()

    horizontal_spacing = 4.2

    vertical_spacing = 3.2

    max_events = max(
        len(events)
        for _, events
        in vehicle_groups
    )

    # ========================================================
    # VEHICLE PATHS
    # ========================================================

    for vehicle_index, (
        vehicle,
        events
    ) in enumerate(
        vehicle_groups
    ):

        y = (
            -vehicle_index
            *
            vertical_spacing
        )

        positions = []

        for event_index, row in enumerate(
            events
        ):

            x = (
                event_index
                *
                horizontal_spacing
            )

            positions.append(
                (
                    x,
                    y
                )
            )

        # ----------------------------------------------------
        # CONNECTING ARROWS
        # ----------------------------------------------------

        for i in range(
            len(positions) - 1
        ):

            x0, y0 = positions[i]

            x1, y1 = positions[
                i + 1
            ]

            fig.add_trace(
                go.Scatter(
                    x=[
                        x0,
                        x1
                    ],

                    y=[
                        y0,
                        y1
                    ],

                    mode="lines",

                    line=dict(
                        width=2
                    ),

                    hoverinfo="skip",

                    showlegend=False
                )
            )

            # Arrowhead close to destination

            arrow_ratio = 0.78

            arrow_x = (
                x0
                +
                (x1 - x0)
                *
                arrow_ratio
            )

            arrow_y = (
                y0
                +
                (y1 - y0)
                *
                arrow_ratio
            )

            fig.add_annotation(
                x=arrow_x,
                y=arrow_y,

                ax=x0,
                ay=y0,

                xref="x",
                yref="y",

                axref="x",
                ayref="y",

                showarrow=True,

                arrowhead=2,

                arrowsize=1,

                arrowwidth=2,

                text=""
            )

        # ----------------------------------------------------
        # EVENT CARDS
        # ----------------------------------------------------

        for event_index, row in enumerate(
            events
        ):

            x, y = positions[
                event_index
            ]

            plate = str(
                row[
                    "Vehicle"
                ]
            )

            location = str(
                row[
                    "Location"
                ]
            )

            detected_date = str(
                row[
                    "Detected Date"
                ]
            )

            detected_time = str(
                row[
                    "Detected Time"
                ]
            )

            # ------------------------------------------------
            # CAR IMAGE
            # ------------------------------------------------

            if car_image_exists:

                fig.add_layout_image(
                    dict(
                        source=car_image,

                        x=x,

                        y=y + 0.55,

                        xref="x",

                        yref="y",

                        sizex=1.55,

                        sizey=1.10,

                        xanchor="center",

                        yanchor="middle",

                        layer="above"
                    )
                )

            else:

                fig.add_annotation(
                    x=x,

                    y=y + 0.55,

                    text="🚗",

                    showarrow=False,

                    font=dict(
                        size=42
                    )
                )

            # ------------------------------------------------
            # TEXT BELOW IMAGE
            # ------------------------------------------------

            text = (
                f"<b>{plate}</b>"
                f"<br>"
                f"{detected_date}"
                f"<br>"
                f"{detected_time}"
                f"<br>"
                f"{location}"
            )

            fig.add_annotation(
                x=x,

                y=y - 0.25,

                text=text,

                showarrow=False,

                xanchor="center",

                yanchor="top",

                align="center",

                font=dict(
                    size=13
                )
            )

    # ========================================================
    # GRAPH SIZE
    # ========================================================

    graph_width = max(
        1100,
        max_events * 330
    )

    graph_height = max(
        500,
        len(vehicle_groups) * 250
    )

    max_x = max(
        1,
        (
            max_events - 1
        )
        *
        horizontal_spacing
        +
        2
    )

    min_y = (
        -(
            max(
                1,
                len(vehicle_groups) - 1
            )
            *
            vertical_spacing
        )
        -
        1.5
    )

    fig.update_layout(

        title=dict(
            text="Vehicle Movement Network",
            x=0.5,
            font=dict(
                size=24
            )
        ),

        width=graph_width,

        height=graph_height,

        template="plotly_white",

        showlegend=False,

        hovermode=False,

        xaxis=dict(
            visible=False,

            range=[
                -1.5,
                max_x
            ],

            fixedrange=True
        ),

        yaxis=dict(
            visible=False,

            range=[
                min_y,
                1.8
            ],

            fixedrange=True
        ),

        margin=dict(
            l=40,
            r=40,
            t=90,
            b=40
        )
    )

    return fig


# ============================================================
# DATABASE + GRAPH (shared component)
# ============================================================

def display_database_and_graph():

    df = database_dataframe()

    if df.empty:

        st.info(
            "No detection records in database yet."
        )

        return

    # ========================================================
    # DATABASE
    # ========================================================

    st.markdown(
        "---"
    )

    st.header(
        "🗄️ Detection Database"
    )

    st.dataframe(
        df.drop(
            columns=["PlateImagePath"],
            errors="ignore"
        ),

        use_container_width=True,

        hide_index=True
    )

    # ========================================================
    # PLATE IMAGE GALLERY
    # ========================================================

    if "PlateImagePath" in df.columns:

        image_rows = df[
            df["PlateImagePath"].notna()
            &
            df["PlateImagePath"].astype(str).ne("None")
            &
            df["PlateImagePath"].astype(str).ne("")
        ]

        if not image_rows.empty:

            st.subheader(
                "📸 Plate Image Gallery"
            )

            gallery_cols = st.columns(
                min(4, len(image_rows))
            )

            for idx, (_, row) in enumerate(
                image_rows.iterrows()
            ):

                img_path = str(
                    row["PlateImagePath"]
                )

                if os.path.exists(img_path):

                    with gallery_cols[
                        idx % len(gallery_cols)
                    ]:

                        st.image(
                            img_path,
                            caption=str(
                                row["Vehicle"]
                            ),
                            use_container_width=True
                        )

    # ========================================================
    # VEHICLE SEARCH
    # ========================================================

    st.subheader(
        "🔎 Vehicle Search"
    )

    unique_vehicles = sorted(
        df[
            "Vehicle"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_vehicle = st.selectbox(
        "Select vehicle",

        [
            "All Vehicles"
        ]
        +
        unique_vehicles,

        key="database_vehicle_select"
    )

    if (
        selected_vehicle
        ==
        "All Vehicles"
    ):

        vehicle_df = df.copy()

    else:

        vehicle_df = df[
            df[
                "Vehicle"
            ].astype(str)
            ==
            selected_vehicle
        ].copy()

    # ========================================================
    # VEHICLE HISTORY
    # ========================================================

    if (
        selected_vehicle
        !=
        "All Vehicles"
    ):

        st.subheader(
            f"📍 Movement History — "
            f"{selected_vehicle}"
        )

        st.dataframe(
            vehicle_df.drop(
                columns=["PlateImagePath"],
                errors="ignore"
            ),

            use_container_width=True,

            hide_index=True
        )

        # Show plate images for this vehicle

        if "PlateImagePath" in vehicle_df.columns:

            image_rows = vehicle_df[
                vehicle_df["PlateImagePath"].notna()
                &
                vehicle_df["PlateImagePath"]
                    .astype(str).ne("None")
                &
                vehicle_df["PlateImagePath"]
                    .astype(str).ne("")
            ]

            if not image_rows.empty:

                st.subheader(
                    "📸 Plate Images"
                )

                gallery_cols = st.columns(
                    min(4, len(image_rows))
                )

                for idx, (_, row) in enumerate(
                    image_rows.iterrows()
                ):

                    img_path = str(
                        row["PlateImagePath"]
                    )

                    if os.path.exists(img_path):

                        with gallery_cols[
                            idx % len(gallery_cols)
                        ]:

                            st.image(
                                img_path,
                                caption=str(
                                    row["Vehicle"]
                                ),
                                use_container_width=True
                            )

    # ========================================================
    # GRAPH
    # ========================================================

    st.subheader(
        "🗺️ Vehicle Movement Network"
    )

    st.caption(
        "car.jpg → number plate → date/time → location "
        "→ arrow → next detection"
    )

    graph = create_vehicle_network_graph(
        vehicle_df
    )

    if graph is not None:

        st.plotly_chart(
            graph,

            use_container_width=False,

            key="vehicle_network_graph"
        )

    else:

        st.warning(
            "Unable to create vehicle network."
        )

    # ========================================================
    # DATABASE MANAGEMENT
    # ========================================================

    st.markdown(
        "---"
    )

    st.subheader(
        "⚙️ Database Management"
    )

    col1, col2 = st.columns(
        2
    )

    with col1:

        if st.button(
            "🗑️ Clear All Database Records",

            use_container_width=True
        ):

            st.session_state[
                "confirm_clear_db"
            ] = True

    with col2:

        st.write(
            f"Total records: "
            f"**{len(df)}**"
        )

    if st.session_state.get(
        "confirm_clear_db",
        False
    ):

        st.warning(
            "This will permanently delete "
            "all detection records."
        )

        c1, c2 = st.columns(
            2
        )

        with c1:

            if st.button(
                "Yes, Delete Everything",

                type="primary"
            ):

                clear_database()

                st.session_state[
                    "confirm_clear_db"
                ] = False

                st.rerun()

        with c2:

            if st.button(
                "Cancel"
            ):

                st.session_state[
                    "confirm_clear_db"
                ] = False

                st.rerun()


# ============================================================
# DATABASE PAGE
# ============================================================

def database_mode():

    st.header(
        "🗄️ ANPR Database"
    )

    df = database_dataframe()

    if df.empty:

        st.info(
            "Database is empty."
        )

        return

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    unique_vehicles = (
        df[
            "Vehicle"
        ]
        .nunique()
    )

    unique_locations = (
        df[
            "Location"
        ]
        .nunique()
    )

    col1, col2, col3 = st.columns(
        3
    )

    with col1:

        st.metric(
            "Total Detections",
            len(df)
        )

    with col2:

        st.metric(
            "Locations",
            unique_locations
        )

    # --------------------------------------------------------
    # TABLE
    # --------------------------------------------------------

    st.subheader(
        "📋 Detection Records"
    )

    st.dataframe(
        df.drop(
            columns=["PlateImagePath"],
            errors="ignore"
        ),

        use_container_width=True,

        hide_index=True
    )

    # --------------------------------------------------------
    # PLATE IMAGE GALLERY
    # --------------------------------------------------------

    if "PlateImagePath" in df.columns:

        image_rows = df[
            df["PlateImagePath"].notna()
            &
            df["PlateImagePath"].astype(str).ne("None")
            &
            df["PlateImagePath"].astype(str).ne("")
        ]

        if not image_rows.empty:

            st.subheader(
                "📸 Plate Image Gallery"
            )

            gallery_cols = st.columns(
                min(4, len(image_rows))
            )

            for idx, (_, row) in enumerate(
                image_rows.iterrows()
            ):

                img_path = str(
                    row["PlateImagePath"]
                )

                if os.path.exists(img_path):

                    with gallery_cols[
                        idx % len(gallery_cols)
                    ]:

                        st.image(
                            img_path,
                            caption=str(
                                row["Vehicle"]
                            ),
                            use_container_width=True
                        )

    # --------------------------------------------------------
    # GRAPH
    # --------------------------------------------------------

    st.subheader(
        "🗺️ Vehicle Movement Network"
    )

    st.caption(
        "The graph is rebuilt directly from SQLite, "
        "so changing pages will not remove it."
    )

    unique_vehicles_list = sorted(
        df[
            "Vehicle"
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    selected_vehicle = st.selectbox(
        "Vehicle",

        [
            "All Vehicles"
        ]
        +
        unique_vehicles_list,

        key="db_page_vehicle"
    )

    if (
        selected_vehicle
        ==
        "All Vehicles"
    ):

        graph_df = df.copy()

    else:

        graph_df = df[
            df[
                "Vehicle"
            ].astype(str)
            ==
            selected_vehicle
        ].copy()

    graph = create_vehicle_network_graph(
        graph_df
    )

    if graph is not None:

        st.plotly_chart(
            graph,

            use_container_width=False,

            key="database_page_graph"
        )

    else:

        st.warning(
            "No graph data available."
        )

    # --------------------------------------------------------
    # DELETE INDIVIDUAL RECORD
    # --------------------------------------------------------

    st.subheader(
        "🗑️ Delete Detection"
    )

    selected_id = st.selectbox(
        "Select record ID",

        df[
            "ID"
        ].tolist()
    )

    if st.button(
        "Delete Selected Record"
    ):

        delete_detection(
            selected_id
        )

        st.success(
            "Record deleted."
        )

        st.rerun()

    # --------------------------------------------------------
    # CLEAR DATABASE
    # --------------------------------------------------------

    if st.button(
        "🗑️ Clear Entire Database",

        type="primary"
    ):

        st.session_state[
            "confirm_database_clear"
        ] = True

    if st.session_state.get(
        "confirm_database_clear",
        False
    ):

        st.warning(
            "Are you sure? "
            "This will delete all records."
        )

        c1, c2 = st.columns(
            2
        )

        with c1:

            if st.button(
                "Confirm Delete All"
            ):

                clear_database()

                st.session_state[
                    "confirm_database_clear"
                ] = False

                st.rerun()

        with c2:

            if st.button(
                "Cancel Delete"
            ):

                st.session_state[
                    "confirm_database_clear"
                ] = False

                st.rerun()

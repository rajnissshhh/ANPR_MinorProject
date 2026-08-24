import sqlite3
import os


# ============================================================
# DATABASE PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DB_PATH = os.path.join(
    BASE_DIR,
    "anpr.db"
)


# ============================================================
# CONNECTION
# ============================================================

def get_connection():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    return conn


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def init_database():

    conn = get_connection()

    cursor = conn.cursor()

    # --------------------------------------------------------
    # Check whether table exists
    # --------------------------------------------------------

    cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        AND name='detections'
    """)

    table_exists = cursor.fetchone()

    # --------------------------------------------------------
    # New database
    # --------------------------------------------------------

    if not table_exists:

        cursor.execute("""
            CREATE TABLE detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                number_plate TEXT NOT NULL,
                location TEXT NOT NULL,
                detection_date TEXT NOT NULL,
                detection_time TEXT NOT NULL
            )
        """)

    else:

        # ----------------------------------------------------
        # Existing database
        # ----------------------------------------------------

        cursor.execute(
            "PRAGMA table_info(detections)"
        )

        columns = [
            row[1]
            for row in cursor.fetchall()
        ]

        # ----------------------------------------------------
        # Old column: numberplate
        # ----------------------------------------------------

        if (
            "numberplate" in columns
            and
            "number_plate" not in columns
        ):

            cursor.execute("""
                ALTER TABLE detections
                RENAME COLUMN numberplate
                TO number_plate
            """)

            columns = [
                "number_plate"
                if c == "numberplate"
                else c
                for c in columns
            ]

        # ----------------------------------------------------
        # Old column: time
        # ----------------------------------------------------

        if (
            "time" in columns
            and
            "detection_time" not in columns
        ):

            cursor.execute("""
                ALTER TABLE detections
                RENAME COLUMN time
                TO detection_time
            """)

            columns = [
                "detection_time"
                if c == "time"
                else c
                for c in columns
            ]

        # ----------------------------------------------------
        # Add missing number_plate
        # ----------------------------------------------------

        if "number_plate" not in columns:

            cursor.execute("""
                ALTER TABLE detections
                ADD COLUMN number_plate TEXT
            """)

        # ----------------------------------------------------
        # Add missing location
        # ----------------------------------------------------

        if "location" not in columns:

            cursor.execute("""
                ALTER TABLE detections
                ADD COLUMN location TEXT
            """)

        # ----------------------------------------------------
        # Add missing date
        # ----------------------------------------------------

        if "detection_date" not in columns:

            cursor.execute("""
                ALTER TABLE detections
                ADD COLUMN detection_date TEXT
            """)

        # ----------------------------------------------------
        # Add missing time
        # ----------------------------------------------------

        if "detection_time" not in columns:

            cursor.execute("""
                ALTER TABLE detections
                ADD COLUMN detection_time TEXT
            """)

    conn.commit()
    conn.close()


# ============================================================
# SAVE DETECTION
# ============================================================

def save_detection_to_db(
    number_plate,
    location,
    detection_date,
    detection_time
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO detections
        (
            number_plate,
            location,
            detection_date,
            detection_time
        )
        VALUES (?, ?, ?, ?)
    """, (
        number_plate,
        location,
        detection_date,
        detection_time
    ))

    conn.commit()

    conn.close()


# ============================================================
# GET ALL DETECTIONS
# ============================================================

def get_all_detections():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            number_plate,
            location,
            detection_date,
            detection_time
        FROM detections
        ORDER BY
            detection_date ASC,
            detection_time ASC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows


# ============================================================
# DELETE ALL DETECTIONS
# ============================================================

def clear_database():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM detections"
    )

    conn.commit()

    conn.close()


# ============================================================
# DELETE ONE DETECTION
# ============================================================

def delete_detection(
    detection_id
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM detections
        WHERE id = ?
        """,
        (
            detection_id,
        )
    )

    conn.commit()

    conn.close()


# ============================================================
# INITIALIZE
# ============================================================

if __name__ == "__main__":

    init_database()

    print(
        "===================================="
    )

    print(
        "ANPR SQLite Database Ready"
    )

    print(
        f"Database: {DB_PATH}"
    )

    print(
        "Table: detections"
    )

    print(
        "Columns:"
    )

    print(
        "id"
    )

    print(
        "number_plate"
    )

    print(
        "location"
    )

    print(
        "detection_date"
    )

    print(
        "detection_time"
    )

    print(
        "===================================="
    )
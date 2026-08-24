import numpy as np

from config import (
    TRACK_IOU_THRESHOLD,
    TRACK_MAX_AGE,
)


 
# IOU HELPER
 

def compute_iou(boxA, boxB):
    """
    Compute Intersection-over-Union between two
    boxes in (x1, y1, x2, y2) format.
    """

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)

    intersection = inter_w * inter_h

    if intersection == 0:
        return 0.0

    area_A = (
        (boxA[2] - boxA[0])
        *
        (boxA[3] - boxA[1])
    )

    area_B = (
        (boxB[2] - boxB[0])
        *
        (boxB[3] - boxB[1])
    )

    union = area_A + area_B - intersection

    if union <= 0:
        return 0.0

    return intersection / union


 
# VEHICLE TRACKER
 

class VehicleTracker:
    """
    Lightweight IoU-based vehicle tracker.

    For each frame, call update(boxes) with a list
    of (x1, y1, x2, y2) bounding boxes detected in
    that frame.  Returns a list of integer track IDs,
    one per input box.

    Tracks that have not been matched for more than
    TRACK_MAX_AGE consecutive frames are discarded.
    """

    def __init__(self):

        # {track_id: {"box": ..., "age": int}}
        self._tracks = {}

        self._next_id = 0

    # ------------------------------------------------

    def update(
        self,
        boxes,
        frame_number=0
    ):
        """
        Match boxes to existing tracks by IoU.

        Parameters
        ----------
        boxes : list of (x1, y1, x2, y2)
        frame_number : int  (used only for aging)

        Returns
        -------
        list of int  – track_id for each input box
        """

        if not boxes:

            # Age all tracks and prune dead ones
            self._age_and_prune()

            return []

        track_ids = list(
            self._tracks.keys()
        )

        assigned_track = [
            None
        ] * len(boxes)

        matched_tracks = set()

        # ------------------------------------------
        # Greedy IoU matching
        # ------------------------------------------

        iou_matrix = np.zeros(
            (len(boxes), len(track_ids))
        )

        for b_idx, box in enumerate(boxes):

            for t_idx, tid in enumerate(track_ids):

                iou_matrix[b_idx, t_idx] = (
                    compute_iou(
                        box,
                        self._tracks[tid]["box"]
                    )
                )

        # Sort candidate pairs by IoU descending

        pairs = []

        for b_idx in range(len(boxes)):

            for t_idx in range(len(track_ids)):

                pairs.append(
                    (
                        iou_matrix[b_idx, t_idx],
                        b_idx,
                        t_idx
                    )
                )

        pairs.sort(
            key=lambda x: x[0],
            reverse=True
        )

        matched_boxes = set()

        for iou, b_idx, t_idx in pairs:

            if iou < TRACK_IOU_THRESHOLD:

                break

            if (
                b_idx in matched_boxes
                or
                track_ids[t_idx] in matched_tracks
            ):

                continue

            tid = track_ids[t_idx]

            assigned_track[b_idx] = tid

            matched_boxes.add(b_idx)

            matched_tracks.add(tid)

            # Update stored box and reset age

            self._tracks[tid]["box"] = (
                boxes[b_idx]
            )

            self._tracks[tid]["age"] = 0

        # ------------------------------------------
        # Create new tracks for unmatched detections
        # ------------------------------------------

        for b_idx, box in enumerate(boxes):

            if assigned_track[b_idx] is None:

                new_id = self._next_id

                self._next_id += 1

                self._tracks[new_id] = {
                    "box": box,
                    "age": 0
                }

                assigned_track[b_idx] = new_id

        # ------------------------------------------
        # Age unmatched existing tracks
        # ------------------------------------------

        for tid in track_ids:

            if tid not in matched_tracks:

                self._tracks[tid]["age"] += 1

        # ------------------------------------------
        # Prune dead tracks
        # ------------------------------------------

        self._age_and_prune(
            only_dead=True
        )

        return assigned_track

    # ------------------------------------------------

    def _age_and_prune(
        self,
        only_dead=False
    ):

        dead = [
            tid
            for tid, info in self._tracks.items()
            if info["age"] > TRACK_MAX_AGE
        ]

        for tid in dead:

            del self._tracks[tid]

        if not only_dead:

            for tid in self._tracks:

                self._tracks[tid]["age"] += 1

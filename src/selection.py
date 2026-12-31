from __future__ import annotations
from typing import Any

Detection = dict[str, Any]


def hit_test(detections: list[Detection], x: int, y: int) -> Detection | None:
    # Prefer the smallest containing box when detections overlap.
    candidates = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            candidates.append((max(1, (x2 - x1) * (y2 - y1)), d))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def find_by_track_id(detections: list[Detection], track_id: int | None) -> Detection | None:
    if track_id is None:
        return None
    return next((d for d in detections if d.get("track_id") == track_id), None)


class Selection:
    """Remembers one tracked object so it can be followed across frames."""

    def __init__(self) -> None:
        self.track_id: int | None = None

    def select(self, detection: Detection | None) -> Detection | None:
        self.track_id = detection.get("track_id") if detection else None
        return detection

    def current(self, detections: list[Detection]) -> Detection | None:
        return find_by_track_id(detections, self.track_id)

    def clear(self) -> None:
        self.track_id = None


def to_frame_point(click: dict[str, Any], frame_width: int, frame_height: int) -> tuple[int, int]:
    """Map a click on the displayed preview back to frame pixels."""
    shown_width = click.get("width") or frame_width
    shown_height = click.get("height") or frame_height
    return (int(round(click["x"] * frame_width / shown_width)),
            int(round(click["y"] * frame_height / shown_height)))

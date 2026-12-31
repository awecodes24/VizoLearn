"""Frame resizing and box drawing. Shared by the app and the benchmark."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# OpenCV colours are BGR.
BOX_COLOUR = (226, 92, 91)      # #5b5ce2
SELECTED_COLOUR = (111, 163, 18)  # #12a36f


def limit_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame
    # Video encoders want even dimensions.
    size = (max_width // 2 * 2, int(round(height * max_width / width)) // 2 * 2)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def annotate(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    selected_id: int | None = None,
) -> np.ndarray:
    """Draw boxes onto `frame` in place and return it."""
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        selected = selected_id is not None and d.get("track_id") == selected_id
        colour = SELECTED_COLOUR if selected else BOX_COLOUR
        label = f"{d['name']}  {d['confidence']:.0%}"
        if selected:
            label = f"selected: {label}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 5 if selected else 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        top = max(0, y1 - th - 12)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + 12), colour, -1)
        cv2.putText(frame, label, (x1 + 5, top + th + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (255, 255, 255), 2)
    return frame

"""Streamlit component for marking the ball with a rectangle on a shot frame."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_component = components.declare_component(
    "ball_selector",
    path=str(Path(__file__).parent / "web"),
)


def ball_selector(
    jpeg_bytes: bytes,
    *,
    automatic_bbox: list[float] | None = None,
    manual_bbox: list[float] | None = None,
    key: str | None = None,
) -> dict[str, Any] | None:
    """Show a frame with zoom and drag-to-select.

    Boxes are [x1, y1, x2, y2] in original image pixels. Returns
    {"bbox": [...], "id": ...} for the latest selection, or None. The id differs
    for every drag, so callers can tell a new selection from a rerun.
    """

    encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    return _component(
        src=f"data:image/jpeg;base64,{encoded}",
        automatic_bbox=automatic_bbox,
        manual_bbox=manual_bbox,
        key=key,
        default=None,
    )

"""Coordinate transforms used by the vision-to-xG pipeline."""

from __future__ import annotations

from typing import Literal

import numpy as np

PITCH_HALF_LENGTH_M = 52.5

STATSBOMB_LENGTH = 120.0
STATSBOMB_WIDTH = 80.0
STATSBOMB_GOAL_X = 120.0
STATSBOMB_GOAL_Y = 40.0
METERS_PER_STATSBOMB_UNIT = 0.9144

GoalSide = Literal["left", "right"]


def validate_homography(image_to_world: np.ndarray) -> np.ndarray:
    """Return a validated float64 image-to-world homography."""

    homography = np.asarray(image_to_world, dtype=np.float64)
    if homography.shape != (3, 3):
        raise ValueError(
            "image_to_world must be a 3x3 matrix; "
            f"received {homography.shape}."
        )
    if not np.isfinite(homography).all():
        raise ValueError("image_to_world contains non-finite values.")
    if abs(float(np.linalg.det(homography))) < 1e-12:
        raise ValueError("image_to_world is singular.")
    return homography


def pixel_to_world(
    pixel_x: float,
    pixel_y: float,
    image_to_world: np.ndarray,
) -> tuple[float, float]:
    """Project an image point onto the PnLCalib ground plane."""

    if not np.isfinite([pixel_x, pixel_y]).all():
        raise ValueError("Pixel coordinates must be finite.")

    homography = validate_homography(image_to_world)
    pixel = np.array([pixel_x, pixel_y, 1.0], dtype=np.float64)
    world_homogeneous = homography @ pixel
    scale = float(world_homogeneous[2])

    if abs(scale) < 1e-12:
        raise ValueError(
            "The image point cannot be projected because its homogeneous "
            "scale is too close to zero."
        )

    world_x = float(world_homogeneous[0] / scale)
    world_y = float(world_homogeneous[1] / scale)
    if not np.isfinite([world_x, world_y]).all():
        raise ValueError("The projected world coordinates are not finite.")
    return world_x, world_y


def world_to_statsbomb(
    world_x: float,
    world_y: float,
    goal_side: GoalSide,
) -> tuple[float, float]:
    """Convert centered PnLCalib metres to attacking StatsBomb coordinates.

    The xG model always expects the attacked goal at ``x=120``.  The offset
    from the centre of the attacked goal line is converted from metres to
    StatsBomb units (yards).  For a goal on the left, both axes are rotated
    by 180 degrees.  Values are deliberately not clipped so calibration
    errors remain visible to callers.
    """

    if goal_side not in ("left", "right"):
        raise ValueError("goal_side must be either 'left' or 'right'.")
    if not np.isfinite([world_x, world_y]).all():
        raise ValueError("World coordinates must be finite.")

    if goal_side == "right":
        # Attacked goal line at world_x = +52.5 m.
        offset_x_m = PITCH_HALF_LENGTH_M - world_x
        offset_y_m = world_y
    else:
        # Attacked goal line at world_x = -52.5 m; rotate by 180 degrees.
        offset_x_m = world_x + PITCH_HALF_LENGTH_M
        offset_y_m = -world_y

    statsbomb_x = STATSBOMB_GOAL_X - offset_x_m / METERS_PER_STATSBOMB_UNIT
    statsbomb_y = STATSBOMB_GOAL_Y + offset_y_m / METERS_PER_STATSBOMB_UNIT
    return float(statsbomb_x), float(statsbomb_y)


def statsbomb_goal_offset_m(
    statsbomb_x: float,
    statsbomb_y: float,
) -> tuple[float, float]:
    """Offset from the centre of the attacked goal line in metres."""

    return (
        (STATSBOMB_GOAL_X - statsbomb_x) * METERS_PER_STATSBOMB_UNIT,
        (STATSBOMB_GOAL_Y - statsbomb_y) * METERS_PER_STATSBOMB_UNIT,
    )


def is_position_inside_pitch(
    statsbomb_x: float,
    statsbomb_y: float,
) -> bool:
    """Check StatsBomb pitch bounds without changing the coordinates."""

    return (
        0.0 <= statsbomb_x <= STATSBOMB_LENGTH
        and 0.0 <= statsbomb_y <= STATSBOMB_WIDTH
    )

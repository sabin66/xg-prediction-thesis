"""Shot geometry in the StatsBomb 120 x 80 coordinate system."""

from __future__ import annotations

import math


GOAL_X = 120.0
GOAL_Y_CENTER = 40.0
GOAL_Y_LEFT_POST = 36.0
GOAL_Y_RIGHT_POST = 44.0


def _validate_position(statsbomb_x: float, statsbomb_y: float) -> None:
    if not math.isfinite(statsbomb_x) or not math.isfinite(statsbomb_y):
        raise ValueError("StatsBomb coordinates must be finite.")


def calculate_distance_to_goal(
    statsbomb_x: float,
    statsbomb_y: float,
) -> float:
    """Return Euclidean distance to the goal centre in StatsBomb units."""

    _validate_position(statsbomb_x, statsbomb_y)
    return math.hypot(
        GOAL_X - statsbomb_x,
        GOAL_Y_CENTER - statsbomb_y,
    )


def calculate_shot_angle(
    statsbomb_x: float,
    statsbomb_y: float,
) -> float:
    """Return the visible goal angle in radians.

    ``atan2(abs(cross), dot)`` is equivalent to the training feature formula,
    while remaining stable around the goal line and the posts.
    """

    _validate_position(statsbomb_x, statsbomb_y)
    left_x = GOAL_X - statsbomb_x
    left_y = GOAL_Y_LEFT_POST - statsbomb_y
    right_x = GOAL_X - statsbomb_x
    right_y = GOAL_Y_RIGHT_POST - statsbomb_y

    cross = left_x * right_y - left_y * right_x
    dot = left_x * right_x + left_y * right_y
    return math.atan2(abs(cross), dot)

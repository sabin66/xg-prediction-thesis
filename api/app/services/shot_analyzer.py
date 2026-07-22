"""End-to-end orchestration from a shot frame to an xG probability."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .ball_detection import BallDetector, get_ball_detector
from .camera_calibration import PnLCalibrator, get_camera_calibrator
from .coordinate_transform import (
    is_position_inside_pitch,
    pixel_to_world,
    world_to_statsbomb,
)
from .errors import AnalysisError, AnalysisIssue, IssueCode, warning
from .geometry import calculate_distance_to_goal, calculate_shot_angle
from .xg_predictor import XGPredictor, get_xg_predictor


ALLOWED_BODY_PARTS = frozenset({"Head", "Left Foot", "Other", "Right Foot"})
ALLOWED_SHOT_TYPES = frozenset({"Corner", "Free Kick", "Open Play", "Penalty"})
ALLOWED_TECHNIQUES = frozenset(
    {
        "Backheel",
        "Diving Header",
        "Half Volley",
        "Lob",
        "Normal",
        "Overhead Kick",
        "Volley",
    }
)
ALLOWED_PLAY_PATTERNS = frozenset(
    {
        "From Corner",
        "From Counter",
        "From Free Kick",
        "From Goal Kick",
        "From Keeper",
        "From Kick Off",
        "From Throw In",
        "Other",
        "Regular Play",
    }
)


def _metadata_error(message: str, **details: Any) -> AnalysisError:
    return AnalysisError(
        IssueCode.INVALID_METADATA,
        message,
        details=details,
    )


def _parse_integer(
    values: Mapping[str, Any],
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    value = values[name]
    if isinstance(value, bool):
        raise _metadata_error(f"'{name}' must be an integer.", field=name)
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise _metadata_error(
            f"'{name}' must be an integer.", field=name, value=value
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise _metadata_error(f"'{name}' must be an integer.", field=name)
    if not minimum <= parsed <= maximum:
        raise _metadata_error(
            f"'{name}' must be between {minimum} and {maximum}.",
            field=name,
            value=parsed,
        )
    return parsed


def _parse_boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise _metadata_error(
        "'under_pressure' must be a boolean.",
        field="under_pressure",
        value=value,
    )


def _parse_category(
    values: Mapping[str, Any],
    name: str,
    allowed: frozenset[str],
) -> str:
    value = values[name]
    if not isinstance(value, str) or not value.strip():
        raise _metadata_error(
            f"'{name}' must be a non-empty string.", field=name
        )
    value = value.strip()
    if value not in allowed:
        raise _metadata_error(
            f"'{name}' is not a category known by the xG training data.",
            field=name,
            value=value,
            allowed_values=sorted(allowed),
        )
    return value


@dataclass(frozen=True)
class ShotMetadata:
    goal_side: str
    minute: int
    second: int
    shot_body_part: str
    shot_type: str
    shot_technique: str
    play_pattern: str
    under_pressure: bool

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ShotMetadata":
        required = {
            "goal_side",
            "minute",
            "second",
            "shot_body_part",
            "shot_type",
            "shot_technique",
            "play_pattern",
            "under_pressure",
        }
        missing = sorted(required.difference(values))
        if missing:
            raise _metadata_error(
                "Required shot metadata is missing.",
                missing_fields=missing,
            )

        goal_side_value = values["goal_side"]
        if not isinstance(goal_side_value, str):
            raise _metadata_error(
                "'goal_side' must be 'left' or 'right'.", field="goal_side"
            )
        goal_side = goal_side_value.strip().lower()
        if goal_side not in {"left", "right"}:
            raise _metadata_error(
                "'goal_side' must be 'left' or 'right'.",
                field="goal_side",
                value=goal_side,
            )

        return cls(
            goal_side=goal_side,
            minute=_parse_integer(values, "minute", 0, 180),
            second=_parse_integer(values, "second", 0, 59),
            shot_body_part=_parse_category(
                values, "shot_body_part", ALLOWED_BODY_PARTS
            ),
            shot_type=_parse_category(
                values, "shot_type", ALLOWED_SHOT_TYPES
            ),
            shot_technique=_parse_category(
                values, "shot_technique", ALLOWED_TECHNIQUES
            ),
            play_pattern=_parse_category(
                values, "play_pattern", ALLOWED_PLAY_PATTERNS
            ),
            under_pressure=_parse_boolean(values["under_pressure"]),
        )


class ShotAnalyzer:
    """Coordinate calibration, detection, geometry, and prediction."""

    def __init__(
        self,
        calibrator: PnLCalibrator,
        ball_detector: BallDetector,
        xg_predictor: XGPredictor,
    ) -> None:
        self.calibrator = calibrator
        self.ball_detector = ball_detector
        self.xg_predictor = xg_predictor

    @staticmethod
    def _load_image(image: Path | str | np.ndarray) -> np.ndarray:
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.size == 0:
                raise AnalysisError(
                    IssueCode.CALIBRATION_FAILED,
                    "The supplied image array is invalid.",
                )
            return image

        image_path = Path(image).resolve()
        if not image_path.is_file():
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "The shot image does not exist.",
                details={"image_path": str(image_path)},
            )
        try:
            import cv2

            loaded = cv2.imread(str(image_path))
        except Exception as exc:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "The shot image could not be read.",
                details={"image_path": str(image_path), "cause": str(exc)},
            ) from exc
        if loaded is None:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "The shot image could not be decoded.",
                details={"image_path": str(image_path)},
            )
        return loaded

    def analyze(
        self,
        image: Path | str | np.ndarray,
        metadata: ShotMetadata | Mapping[str, Any],
        *,
        manual_ball_bbox: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(metadata, ShotMetadata):
            metadata = ShotMetadata.from_mapping(metadata)

        frame = self._load_image(image)
        try:
            calibration = self.calibrator.calibrate(frame)
        except AnalysisError:
            raise
        except Exception as exc:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "Camera calibration failed for the supplied frame.",
                details={"cause": str(exc)},
            ) from exc

        if manual_ball_bbox is None:
            detection_result = self.ball_detector.detect(frame)
            detection = detection_result.selected
            pixel_x, pixel_y = detection.center
            source = "automatic"
            confidence: float | None = detection.confidence
            bbox = list(detection.bbox)
            center = list(detection.center)
            bottom_center = list(detection.bottom_center)
            detections_count = len(detection_result.detections)
            issues: list[AnalysisIssue] = list(detection_result.warnings)
        else:
            try:
                coordinates = np.asarray(
                    manual_ball_bbox,
                    dtype=np.float64,
                )
            except (TypeError, ValueError) as exc:
                raise AnalysisError(
                    IssueCode.INVALID_BALL_SELECTION,
                    "The manual ball selection contains invalid coordinates.",
                ) from exc

            if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
                raise AnalysisError(
                    IssueCode.INVALID_BALL_SELECTION,
                    "The manual ball selection must contain four finite coordinates.",
                    details={"bbox": list(manual_ball_bbox)},
                )

            x1, y1, x2, y2 = (float(value) for value in coordinates)
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            image_height, image_width = frame.shape[:2]

            if not (
                0.0 <= left < right <= float(image_width)
                and 0.0 <= top < bottom <= float(image_height)
            ):
                raise AnalysisError(
                    IssueCode.INVALID_BALL_SELECTION,
                    "The manual ball selection must lie inside the image.",
                    details={
                        "bbox": [left, top, right, bottom],
                        "image_width": image_width,
                        "image_height": image_height,
                    },
                )

            pixel_x = (left + right) / 2.0
            pixel_y = (top + bottom) / 2.0
            source = "manual"
            confidence = None
            bbox = [left, top, right, bottom]
            center = [pixel_x, pixel_y]
            bottom_center = [pixel_x, bottom]
            detections_count = 0
            issues = []

        try:
            world_x, world_y = pixel_to_world(
                pixel_x,
                pixel_y,
                calibration.image_to_world,
            )
            statsbomb_x, statsbomb_y = world_to_statsbomb(
                world_x,
                world_y,
                metadata.goal_side,
            )
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "The detected ball could not be projected onto the pitch.",
                details={"cause": str(exc)},
            ) from exc

        if not is_position_inside_pitch(statsbomb_x, statsbomb_y):
            issues.append(
                warning(
                    IssueCode.POSITION_OUTSIDE_PITCH,
                    "The projected ball position lies outside the pitch; "
                    "coordinates were not clipped.",
                    statsbomb_x=statsbomb_x,
                    statsbomb_y=statsbomb_y,
                )
            )

        distance = calculate_distance_to_goal(statsbomb_x, statsbomb_y)
        angle = calculate_shot_angle(statsbomb_x, statsbomb_y)
        model_record = {
            "minute": metadata.minute,
            "second": metadata.second,
            "x": statsbomb_x,
            "y": statsbomb_y,
            "distance_to_goal": distance,
            "angle_to_goal": angle,
            "under_pressure": metadata.under_pressure,
            "shot_body_part": metadata.shot_body_part,
            "shot_type": metadata.shot_type,
            "shot_technique": metadata.shot_technique,
            "play_pattern": metadata.play_pattern,
        }
        try:
            xg = self.xg_predictor.predict(model_record)
        except AnalysisError:
            raise
        except Exception as exc:
            raise AnalysisError(
                IssueCode.PREDICTION_FAILED,
                "The xG prediction failed.",
                details={"cause": str(exc)},
            ) from exc

        return {
            "status": "success",
            "ball_detection": {
                "source": source,
                "confidence": confidence,
                "bbox": bbox,
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "position_point": "center",
                "center": center,
                "bottom_center": bottom_center,
                "detections_count": detections_count,
            },
            "position": {
                "world_x": world_x,
                "world_y": world_y,
                "statsbomb_x": statsbomb_x,
                "statsbomb_y": statsbomb_y,
            },
            "geometry": {
                "distance_to_goal": distance,
                "angle_to_goal": angle,
            },
            "prediction": {
                "xg": xg,
                "model": self.xg_predictor.model_name,
            },
            "warnings": [issue.to_dict() for issue in issues],
        }


def build_default_analyzer(
    *,
    device: str | int | None = None,
    ball_confidence: float = 0.15,
    low_ball_confidence: float = 0.25,
    ball_image_size: int = 1280,
) -> ShotAnalyzer:
    """Create an analyzer backed by process-wide cached model instances."""

    return ShotAnalyzer(
        calibrator=get_camera_calibrator(device=device),
        ball_detector=get_ball_detector(
            confidence_threshold=ball_confidence,
            low_confidence_threshold=low_ball_confidence,
            image_size=ball_image_size,
            device=device,
        ),
        xg_predictor=get_xg_predictor(),
    )

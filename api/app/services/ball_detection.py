"""YOLO-based football detection with deterministic candidate selection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .errors import AnalysisError, AnalysisIssue, IssueCode, warning


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = (
    ROOT_DIR / "api" / "models" / "yolo-football-ball-detection.pt"
)
DEFAULT_ULTRALYTICS_CONFIG_DIR = ROOT_DIR / "outputs" / "ultralytics_config"


@dataclass(frozen=True)
class BallDetection:
    """One YOLO ball candidate expressed using regular Python values."""

    bbox: tuple[float, float, float, float]
    confidence: float
    center: tuple[float, float]
    bottom_center: tuple[float, float]

    @classmethod
    def from_bbox(
        cls,
        bbox: Sequence[float],
        confidence: float,
    ) -> "BallDetection":
        if len(bbox) != 4:
            raise ValueError("A bounding box must contain four coordinates.")
        x1, y1, x2, y2 = (float(value) for value in bbox)
        confidence = float(confidence)
        if not np.isfinite([x1, y1, x2, y2, confidence]).all():
            raise ValueError("Detection values must be finite.")
        if x2 < x1 or y2 < y1:
            raise ValueError("Bounding-box maximums cannot be below minimums.")

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        return cls(
            bbox=(x1, y1, x2, y2),
            confidence=confidence,
            center=(center_x, center_y),
            bottom_center=(center_x, y2),
        )


@dataclass(frozen=True)
class BallDetectionResult:
    selected: BallDetection
    detections: tuple[BallDetection, ...]
    warnings: tuple[AnalysisIssue, ...]


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def select_primary_detection(
    detections: Sequence[BallDetection],
    *,
    low_confidence_threshold: float = 0.25,
    candidate_confidence_margin: float = 0.05,
) -> BallDetectionResult:
    """Select the highest-confidence detection and describe ambiguity."""

    if not detections:
        raise AnalysisError(
            IssueCode.BALL_NOT_DETECTED,
            "The ball was not detected in the supplied frame.",
        )
    if not 0.0 <= low_confidence_threshold <= 1.0:
        raise ValueError("low_confidence_threshold must be between 0 and 1.")
    if candidate_confidence_margin < 0.0:
        raise ValueError("candidate_confidence_margin cannot be negative.")

    ordered = tuple(
        sorted(detections, key=lambda item: item.confidence, reverse=True)
    )
    selected = ordered[0]
    issues: list[AnalysisIssue] = []

    if len(ordered) > 1:
        issues.append(
            warning(
                IssueCode.MULTIPLE_BALLS_DETECTED,
                "YOLO returned more than one ball detection; the highest "
                "confidence detection was selected.",
                detections_count=len(ordered),
                selected_confidence=selected.confidence,
            )
        )

        competitive_candidates = [
            item
            for item in ordered
            if selected.confidence - item.confidence
            <= candidate_confidence_margin
        ]
        if len(competitive_candidates) > 1:
            issues.append(
                warning(
                    IssueCode.MULTIPLE_BALL_CANDIDATES,
                    "Several ball candidates have confidence close to the "
                    "selected detection.",
                    candidates_count=len(competitive_candidates),
                    confidence_margin=candidate_confidence_margin,
                )
            )

    if selected.confidence < low_confidence_threshold:
        issues.append(
            warning(
                IssueCode.LOW_BALL_CONFIDENCE,
                "The selected ball detection has low confidence.",
                confidence=selected.confidence,
                threshold=low_confidence_threshold,
            )
        )

    return BallDetectionResult(selected, ordered, tuple(issues))


class BallDetector:
    """Load YOLO lazily and detect the main football in a frame."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        *,
        confidence_threshold: float = 0.15,
        low_confidence_threshold: float = 0.25,
        candidate_confidence_margin: float = 0.05,
        image_size: int = 1280,
        device: str | int | None = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.confidence_threshold = float(confidence_threshold)
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.candidate_confidence_margin = float(candidate_confidence_margin)
        self.image_size = int(image_size)
        self.device = device
        self._model: Any | None = None

        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive.")

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "The YOLO ball-detection weights are missing.",
                details={"model_path": str(self.model_path)},
            )
        try:
            DEFAULT_ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                str(DEFAULT_ULTRALYTICS_CONFIG_DIR),
            )
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
        except Exception as exc:
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "The YOLO ball detector could not be loaded.",
                details={
                    "model_path": str(self.model_path),
                    "cause": str(exc),
                },
            ) from exc
        return self._model

    def detect(self, image: np.ndarray) -> BallDetectionResult:
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "Ball detection requires a valid image array.",
            )

        prediction_arguments: dict[str, Any] = {
            "source": image,
            "imgsz": self.image_size,
            "conf": self.confidence_threshold,
            "verbose": False,
        }
        if self.device is not None:
            prediction_arguments["device"] = self.device

        try:
            results = self._ensure_model().predict(**prediction_arguments)
        except AnalysisError:
            raise
        except Exception as exc:
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "YOLO failed while processing the supplied frame.",
                details={"cause": str(exc)},
            ) from exc

        if not results:
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "YOLO returned no result for the supplied frame.",
            )

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "The ball was not detected in the supplied frame.",
            )

        try:
            bounding_boxes = _to_numpy(boxes.xyxy)
            confidences = _to_numpy(boxes.conf)
            detections = tuple(
                BallDetection.from_bbox(bbox, confidence)
                for bbox, confidence in zip(
                    bounding_boxes,
                    confidences,
                    strict=True,
                )
            )
        except Exception as exc:
            raise AnalysisError(
                IssueCode.BALL_NOT_DETECTED,
                "YOLO returned malformed ball detections.",
                details={"cause": str(exc)},
            ) from exc

        return select_primary_detection(
            detections,
            low_confidence_threshold=self.low_confidence_threshold,
            candidate_confidence_margin=self.candidate_confidence_margin,
        )


@lru_cache(maxsize=None)
def get_ball_detector(
    model_path: str = str(DEFAULT_MODEL_PATH),
    confidence_threshold: float = 0.15,
    low_confidence_threshold: float = 0.25,
    candidate_confidence_margin: float = 0.05,
    image_size: int = 1280,
    device: str | int | None = None,
) -> BallDetector:
    """Return a process-wide detector instance for a given configuration."""

    return BallDetector(
        model_path,
        confidence_threshold=confidence_threshold,
        low_confidence_threshold=low_confidence_threshold,
        candidate_confidence_margin=candidate_confidence_margin,
        image_size=image_size,
        device=device,
    )

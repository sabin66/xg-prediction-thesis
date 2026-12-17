from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from api.app.services.ball_detection import (
    BallDetection,
    BallDetectionResult,
    select_primary_detection,
)
from api.app.services.coordinate_transform import (
    pixel_to_world,
    statsbomb_goal_offset_m,
    world_to_statsbomb,
)
from api.app.services.errors import AnalysisError, IssueCode
from api.app.services.geometry import (
    calculate_distance_to_goal,
    calculate_shot_angle,
)
from api.app.services.shot_analyzer import ShotAnalyzer, ShotMetadata


VALID_METADATA = {
    "goal_side": "right",
    "minute": 53,
    "second": 24,
    "shot_body_part": "Right Foot",
    "shot_type": "Open Play",
    "shot_technique": "Normal",
    "play_pattern": "Regular Play",
    "under_pressure": False,
}


class CoordinateTransformTests(unittest.TestCase):
    def test_pixel_to_world_uses_homogeneous_scale(self) -> None:
        homography = np.array(
            [[2.0, 0.0, 1.0], [0.0, 3.0, -2.0], [0.0, 0.0, 2.0]]
        )
        self.assertEqual(pixel_to_world(4.0, 6.0, homography), (4.5, 8.0))

    def test_world_to_statsbomb_rotates_for_left_goal(self) -> None:
        # A point mirrored through the pitch centre must land on the same
        # StatsBomb coordinates when the attacked goal is on the other side.
        right = world_to_statsbomb(20.0, 10.0, "right")
        left = world_to_statsbomb(-20.0, -10.0, "left")
        self.assertAlmostEqual(right[0], left[0])
        self.assertAlmostEqual(right[1], left[1])

    def test_goal_line_centre_maps_to_goal(self) -> None:
        self.assertEqual(world_to_statsbomb(52.5, 0.0, "right"), (120.0, 40.0))
        self.assertEqual(world_to_statsbomb(-52.5, 0.0, "left"), (120.0, 40.0))

    def test_penalty_spot_matches_statsbomb_penalty_spot(self) -> None:
        # The penalty spot is 11 m (12 yd) from the goal line; StatsBomb
        # places every penalty at x = 108.
        x, y = world_to_statsbomb(52.5 - 11.0, 0.0, "right")
        self.assertAlmostEqual(x, 108.0, delta=0.05)
        self.assertAlmostEqual(y, 40.0)

    def test_goal_offset_round_trip(self) -> None:
        x, y = world_to_statsbomb(35.0, -7.0, "right")
        offset_x, offset_y = statsbomb_goal_offset_m(x, y)
        self.assertAlmostEqual(offset_x, 17.5)
        self.assertAlmostEqual(offset_y, 7.0)

    def test_world_to_statsbomb_does_not_clip(self) -> None:
        x, _ = world_to_statsbomb(100.0, 0.0, "right")
        self.assertGreater(x, 120.0)


class GeometryTests(unittest.TestCase):
    def test_penalty_spot_geometry_matches_training_formula(self) -> None:
        self.assertAlmostEqual(calculate_distance_to_goal(108.0, 40.0), 12.0)
        expected_angle = 2.0 * math.atan2(4.0, 12.0)
        self.assertAlmostEqual(calculate_shot_angle(108.0, 40.0), expected_angle)


class BallSelectionTests(unittest.TestCase):
    def test_selects_highest_confidence_and_reports_ambiguity(self) -> None:
        detections = [
            BallDetection.from_bbox((0, 0, 4, 4), 0.60),
            BallDetection.from_bbox((10, 10, 14, 14), 0.58),
        ]
        result = select_primary_detection(
            detections,
            low_confidence_threshold=0.7,
            candidate_confidence_margin=0.05,
        )
        self.assertEqual(result.selected.confidence, 0.60)
        self.assertEqual(
            {item.code for item in result.warnings},
            {
                IssueCode.MULTIPLE_BALLS_DETECTED,
                IssueCode.MULTIPLE_BALL_CANDIDATES,
                IssueCode.LOW_BALL_CONFIDENCE,
            },
        )

    def test_no_detection_is_a_terminal_error(self) -> None:
        with self.assertRaises(AnalysisError) as context:
            select_primary_detection([])
        self.assertEqual(context.exception.code, IssueCode.BALL_NOT_DETECTED)


class MetadataTests(unittest.TestCase):
    def test_valid_metadata_is_normalized(self) -> None:
        values = dict(VALID_METADATA, goal_side=" RIGHT ", under_pressure="true")
        metadata = ShotMetadata.from_mapping(values)
        self.assertEqual(metadata.goal_side, "right")
        self.assertTrue(metadata.under_pressure)

    def test_invalid_category_has_invalid_metadata_code(self) -> None:
        values = dict(VALID_METADATA, shot_type="Unknown")
        with self.assertRaises(AnalysisError) as context:
            ShotMetadata.from_mapping(values)
        self.assertEqual(context.exception.code, IssueCode.INVALID_METADATA)


class _FakeCalibrator:
    def __init__(self, homography: np.ndarray | None = None) -> None:
        self.homography = (
            np.eye(3, dtype=np.float64) if homography is None else homography
        )
        self.calls = 0

    def calibrate(self, image: np.ndarray) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(image_to_world=self.homography)


class _FailingCalibrator:
    def calibrate(self, image: np.ndarray) -> SimpleNamespace:
        raise AnalysisError(
            IssueCode.CALIBRATION_FAILED,
            "Calibration failed.",
        )


class _FakeDetector:
    def __init__(self, detection: BallDetection) -> None:
        self.detection = detection
        self.calls = 0

    def detect(self, image: np.ndarray) -> BallDetectionResult:
        self.calls += 1
        return BallDetectionResult(self.detection, (self.detection,), ())


class _FailingDetector:
    def detect(self, image: np.ndarray) -> BallDetectionResult:
        raise AnalysisError(
            IssueCode.BALL_NOT_DETECTED,
            "No ball.",
        )


class _FakePredictor:
    model_name = "logistic_regression"

    def __init__(self) -> None:
        self.calls = 0
        self.last_record = None

    def predict(self, record: dict[str, object]) -> float:
        self.calls += 1
        self.last_record = record
        return 0.084


class ShotAnalyzerTests(unittest.TestCase):
    def test_complete_flow_builds_model_record(self) -> None:
        detection = BallDetection.from_bbox((8, 18, 12, 22), 0.9)
        predictor = _FakePredictor()
        analyzer = ShotAnalyzer(
            _FakeCalibrator(),
            _FakeDetector(detection),
            predictor,
        )
        result = analyzer.analyze(
            np.zeros((32, 32, 3), dtype=np.uint8),
            VALID_METADATA,
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["prediction"]["xg"], 0.084)
        self.assertEqual(result["ball_detection"]["source"], "automatic")
        self.assertEqual(result["ball_detection"]["position_point"], "center")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(predictor.calls, 1)
        self.assertAlmostEqual(
            predictor.last_record["x"], result["position"]["statsbomb_x"]
        )
        self.assertAlmostEqual(
            predictor.last_record["angle_to_goal"],
            result["geometry"]["angle_to_goal"],
        )

    def test_manual_ball_bbox_is_normalized_and_skips_detector(self) -> None:
        detection = BallDetection.from_bbox((1, 1, 2, 2), 0.9)
        detector = _FakeDetector(detection)
        analyzer = ShotAnalyzer(
            _FakeCalibrator(),
            detector,
            _FakePredictor(),
        )

        result = analyzer.analyze(
            np.zeros((32, 32, 3), dtype=np.uint8),
            VALID_METADATA,
            manual_ball_bbox=(12.0, 14.0, 4.0, 6.0),
        )

        ball = result["ball_detection"]
        self.assertEqual(ball["source"], "manual")
        self.assertIsNone(ball["confidence"])
        self.assertEqual(ball["bbox"], [4.0, 6.0, 12.0, 14.0])
        self.assertEqual(ball["center"], [8.0, 10.0])
        self.assertEqual(ball["bottom_center"], [8.0, 14.0])
        self.assertEqual(ball["detections_count"], 0)
        self.assertEqual(detector.calls, 0)

    def test_manual_ball_bbox_outside_image_is_rejected(self) -> None:
        detection = BallDetection.from_bbox((1, 1, 2, 2), 0.9)
        detector = _FakeDetector(detection)
        predictor = _FakePredictor()
        analyzer = ShotAnalyzer(
            _FakeCalibrator(),
            detector,
            predictor,
        )

        with self.assertRaises(AnalysisError) as context:
            analyzer.analyze(
                np.zeros((32, 32, 3), dtype=np.uint8),
                VALID_METADATA,
                manual_ball_bbox=(-1.0, 4.0, 10.0, 12.0),
            )

        self.assertEqual(
            context.exception.code,
            IssueCode.INVALID_BALL_SELECTION,
        )
        self.assertEqual(detector.calls, 0)
        self.assertEqual(predictor.calls, 0)

    def test_outside_position_is_not_clipped(self) -> None:
        detection = BallDetection.from_bbox((998, 18, 1002, 22), 0.9)
        analyzer = ShotAnalyzer(
            _FakeCalibrator(),
            _FakeDetector(detection),
            _FakePredictor(),
        )
        result = analyzer.analyze(
            np.zeros((32, 32, 3), dtype=np.uint8),
            VALID_METADATA,
        )
        self.assertGreater(result["position"]["statsbomb_x"], 120.0)
        self.assertIn(
            IssueCode.POSITION_OUTSIDE_PITCH.value,
            {item["code"] for item in result["warnings"]},
        )

    def test_ball_failure_stops_before_prediction(self) -> None:
        predictor = _FakePredictor()
        analyzer = ShotAnalyzer(
            _FakeCalibrator(),
            _FailingDetector(),
            predictor,
        )
        with self.assertRaises(AnalysisError) as context:
            analyzer.analyze(
                np.zeros((32, 32, 3), dtype=np.uint8),
                VALID_METADATA,
            )
        self.assertEqual(context.exception.code, IssueCode.BALL_NOT_DETECTED)
        self.assertEqual(predictor.calls, 0)

    def test_calibration_failure_stops_before_detection(self) -> None:
        detection = BallDetection.from_bbox((8, 18, 12, 22), 0.9)
        detector = _FakeDetector(detection)
        predictor = _FakePredictor()
        analyzer = ShotAnalyzer(
            _FailingCalibrator(),
            detector,
            predictor,
        )
        with self.assertRaises(AnalysisError) as context:
            analyzer.analyze(
                np.zeros((32, 32, 3), dtype=np.uint8),
                VALID_METADATA,
            )
        self.assertEqual(context.exception.code, IssueCode.CALIBRATION_FAILED)
        self.assertEqual(detector.calls, 0)
        self.assertEqual(predictor.calls, 0)


if __name__ == "__main__":
    unittest.main()

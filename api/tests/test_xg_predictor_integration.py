from __future__ import annotations

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("sklearn") is not None,
    "scikit-learn is not installed",
)
class XGPredictorIntegrationTests(unittest.TestCase):
    def test_exported_pipeline_predicts_positive_class_probability(self) -> None:
        from api.app.services.errors import AnalysisError, IssueCode
        from api.app.services.xg_predictor import get_xg_predictor

        predictor = get_xg_predictor()
        record = {
            "minute": 53,
            "second": 24,
            "x": 98.203,
            "y": 13.558,
            "distance_to_goal": 30.1,
            "angle_to_goal": 0.21,
            "under_pressure": False,
            "shot_body_part": "Right Foot",
            "shot_type": "Open Play",
            "shot_technique": "Normal",
            "play_pattern": "Regular Play",
        }
        xg = predictor.predict(record)

        self.assertGreaterEqual(xg, 0.0)
        self.assertLessEqual(xg, 1.0)
        self.assertEqual(predictor.pipeline.classes_.tolist(), [0, 1])
        self.assertIs(predictor, get_xg_predictor())

        invalid_record = dict(record)
        del invalid_record["play_pattern"]
        with self.assertRaises(AnalysisError) as context:
            predictor.predict(invalid_record)
        self.assertEqual(context.exception.code, IssueCode.PREDICTION_FAILED)


if __name__ == "__main__":
    unittest.main()

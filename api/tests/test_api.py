from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.app.main import app
from api.app.routers.analyze import MAX_IMAGE_SIZE_BYTES


ROOT_DIR = Path(__file__).resolve().parents[2]
VALID_IMAGE_PATH = ROOT_DIR / "data" / "vision" / "images" / "shot5.png"


def valid_form_data(**overrides: str) -> dict[str, str]:
    data = {
        "goal_side": "right",
        "minute": "53",
        "second": "24",
        "shot_body_part": "Right Foot",
        "shot_type": "Open Play",
        "shot_technique": "Normal",
        "play_pattern": "Regular Play",
        "under_pressure": "false",
    }
    data.update(overrides)
    return data


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_context.__exit__(None, None, None)

    def test_health(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_model_info(self) -> None:
        response = self.client.get("/model-info")

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["classes"], [0, 1])
        self.assertEqual(result["positive_class"], 1)
        self.assertEqual(len(result["columns"]), 11)

    def test_analyze_without_image_returns_422(self) -> None:
        response = self.client.post("/analyze", data=valid_form_data())

        self.assertEqual(response.status_code, 422)

    def test_analyze_rejects_unsupported_content_type(self) -> None:
        response = self.client.post(
            "/analyze",
            files={"image": ("notes.txt", b"hello", "text/plain")},
            data=valid_form_data(),
        )

        self.assertEqual(response.status_code, 415)

    def test_analyze_rejects_invalid_image_bytes(self) -> None:
        response = self.client.post(
            "/analyze",
            files={"image": ("fake.png", b"not an image", "image/png")},
            data=valid_form_data(),
        )

        self.assertEqual(response.status_code, 400)

    def test_analyze_rejects_image_larger_than_limit(self) -> None:
        oversized_image = b"0" * (MAX_IMAGE_SIZE_BYTES + 1)

        response = self.client.post(
            "/analyze",
            files={"image": ("large.png", oversized_image, "image/png")},
            data=valid_form_data(),
        )

        self.assertEqual(response.status_code, 413)

    def test_analyze_maps_invalid_metadata_to_422(self) -> None:
        with VALID_IMAGE_PATH.open("rb") as image:
            response = self.client.post(
                "/analyze",
                files={"image": ("shot5.png", image, "image/png")},
                data=valid_form_data(shot_type="Unknown"),
            )

        self.assertEqual(response.status_code, 422)
        result = response.json()
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "INVALID_METADATA")

    def test_analyze_rejects_partial_manual_ball_bbox(self) -> None:
        with VALID_IMAGE_PATH.open("rb") as image:
            response = self.client.post(
                "/analyze",
                files={"image": ("shot5.png", image, "image/png")},
                data=valid_form_data(ball_x1="600", ball_y1="350"),
            )

        self.assertEqual(response.status_code, 422)
        result = response.json()
        self.assertEqual(result["status"], "error")
        self.assertEqual(
            result["error"]["code"],
            "INVALID_BALL_SELECTION",
        )

    def test_analyze_accepts_manual_ball_bbox(self) -> None:
        form_data = valid_form_data(
            ball_x1="600",
            ball_y1="350",
            ball_x2="620",
            ball_y2="370",
        )
        with VALID_IMAGE_PATH.open("rb") as image:
            response = self.client.post(
                "/analyze",
                files={"image": ("shot5.png", image, "image/png")},
                data=form_data,
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        ball = result["ball_detection"]
        self.assertEqual(ball["source"], "manual")
        self.assertIsNone(ball["confidence"])
        self.assertEqual(ball["bbox"], [600.0, 350.0, 620.0, 370.0])
        self.assertEqual(ball["center"], [610.0, 360.0])

    def test_analyze_valid_image_returns_success(self) -> None:
        with VALID_IMAGE_PATH.open("rb") as image:
            response = self.client.post(
                "/analyze",
                files={"image": ("shot5.png", image, "image/png")},
                data=valid_form_data(),
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "success")
        self.assertGreater(result["ball_detection"]["confidence"], 0.0)
        self.assertGreaterEqual(result["position"]["statsbomb_x"], 0.0)
        self.assertLessEqual(result["position"]["statsbomb_x"], 120.0)
        self.assertGreaterEqual(result["position"]["statsbomb_y"], 0.0)
        self.assertLessEqual(result["position"]["statsbomb_y"], 80.0)
        self.assertGreaterEqual(result["geometry"]["distance_to_goal"], 0.0)
        self.assertGreaterEqual(result["prediction"]["xg"], 0.0)
        self.assertLessEqual(result["prediction"]["xg"], 1.0)
        self.assertIsInstance(result["warnings"], list)


if __name__ == "__main__":
    unittest.main()

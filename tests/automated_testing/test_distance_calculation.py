import math
import pytest
import csv
from pathlib import Path
from collections.abc import Generator
from api.app.services.coordinate_transform import statsbomb_goal_offset_m
from api.app.services.shot_analyzer import build_default_analyzer
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error, max_error

def create_pathlist():
    return Path(__file__).parent.glob("*/*.png")

def create_list_of_paths(paths: Generator[Path, None, None]):
    return sorted(paths)

class TestDistanceCalculation:
    ERROR_MARGIN = 2
    MAX_DISTANCE_M = 35
    VALID_SIDES = {"left", "right"}
    METADATA = {
    "minute": 53,
    "second": 24,
    "shot_body_part": "Right Foot",
    "shot_type": "Open Play",
    "shot_technique": "Normal",
    "play_pattern": "Regular Play",
    "under_pressure": False,
    }

    @pytest.fixture(scope="class")
    @classmethod
    def analyzer(cls):
        analyzer = build_default_analyzer()
        yield analyzer

    @pytest.fixture(scope="class")
    @classmethod
    def collector(cls):
        values = []
        yield values
        if len(values) == 0:
            return
        expected, predicted = zip(*values)
        mse = mean_squared_error(expected, predicted)
        mae = mean_absolute_error(expected, predicted)
        rmse = root_mean_squared_error(expected, predicted)
        max_e = max_error(expected, predicted)
        print(f"\nMSE : {mse:.3f} m^2"
              f"\nMAE : {mae:.3f} m"
              f"\nRMSE : {rmse:.3f} m"
              f"\nMAX_ERROR : {max_e:.3f} m")

    @classmethod
    def parse_filename(cls, image_path: Path) -> tuple[str, float]:
        split_image_name = image_path.stem.split("_")
        if len(split_image_name) != 2:
            raise ValueError(f"Expected 2 values after splitting a filename, got {len(split_image_name)}")
        side, distance = split_image_name
        if side.lower() not in cls.VALID_SIDES:
            raise ValueError("Side should be 'right' or 'left'.")
        try:
            distance = float(distance)
        except ValueError:
            raise ValueError("Distance should be int or decimal.")
        if distance <= 0 or distance > cls.MAX_DISTANCE_M or not math.isfinite(distance):
            raise ValueError("Invalid distance value.")
        return side, distance

    @staticmethod
    def goal_offset_in_meters(statsbomb_x, statsbomb_y) -> tuple[float, float]:
        return statsbomb_goal_offset_m(statsbomb_x, statsbomb_y)

    @staticmethod
    def calculate_distance(x: float, y: float):
        return math.hypot(x, y)
    
    @pytest.mark.parametrize("image_path",
    create_list_of_paths(create_pathlist())
    )
    def test_distance(self, analyzer, image_path: Path, collector):
        side, distance = self.parse_filename(image_path=image_path)
        data = analyzer.analyze(image=image_path, metadata={**self.METADATA, "goal_side": side})
        meters_x, meters_y = self.goal_offset_in_meters(data["position"]["statsbomb_x"], data["position"]["statsbomb_y"])
        distance_analyzer = self.calculate_distance(x=meters_x, y=meters_y)
        error = distance_analyzer - distance
        collector.append([distance, distance_analyzer])
        print("\nPhoto : ", image_path.name, "\nDifference between actual and expected distance: ", abs(error))
        assert abs(error) < self.ERROR_MARGIN , f"Difference between actual and expected distance is greater than {self.ERROR_MARGIN} meters."
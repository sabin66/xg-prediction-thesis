import math
import pytest
from pathlib import Path
from collections.abc import Generator
from api.app.services.shot_analyzer import build_default_analyzer
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error

def create_pathlist():
    return Path(__file__).parent.glob("*/*.png")

def create_list_of_paths(paths: Generator[Path, None, None]):
    return list(sorted(paths))

class TestDistanceCalculation:
    ERROR_MARGIN = 2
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
        expected, predicted = zip(*values)
        mse = mean_squared_error(expected, predicted)
        mae = mean_absolute_error(expected, predicted)
        rmse = root_mean_squared_error(expected, predicted)
        print(f"\nMSE : {mse:.3f} m^2"
              f"\nMAE : {mae:.3f} m"
              f"\nRMSE : {rmse:.3f} m")

    @staticmethod
    def parse_filename(image_path: Path) -> tuple[str, str]:
        split_image_name = image_path.stem.split("_")
        return split_image_name[0], split_image_name[1]

    @staticmethod
    def statsbomb_to_meters(statsbomb_x, statsbomb_y) -> list[float]:
        return [(120-statsbomb_x)*105/120, (40-statsbomb_y)*68/80]

    @staticmethod
    def calculate_distance(x, y):
        return round(math.hypot(x,y),2)
    
    @pytest.mark.parametrize("image_path",
    create_list_of_paths(create_pathlist())
    )
    def test_distance(self, analyzer, image_path, collector):
        side, distance = self.parse_filename(image_path=image_path)
        data = analyzer.analyze(image=image_path, metadata={**self.METADATA, "goal_side": side})
        meters_x, meters_y = self.statsbomb_to_meters(data["position"]["statsbomb_x"], data["position"]["statsbomb_y"])
        distance_analyzer = self.calculate_distance(x=meters_x, y=meters_y)
        error = distance_analyzer - float(distance)
        collector.append([float(distance), distance_analyzer])
        print("Difference between actual and expected distance: ", abs(error))
        assert abs(error) < self.ERROR_MARGIN , f"Difference between actual and expected distance is greater than {self.ERROR_MARGIN} meters."
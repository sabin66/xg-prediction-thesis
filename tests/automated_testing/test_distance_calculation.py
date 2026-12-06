import math
import pytest
from pathlib import Path
from collections.abc import Generator
from api.app.services.shot_analyzer import build_default_analyzer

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
    def analyzer(self):
        analyzer = build_default_analyzer()
        yield analyzer

    @staticmethod
    def parse_filename(image_path: Path) -> tuple[str, str]:
        split_image_name = image_path.stem.split("_")
        return split_image_name[0], split_image_name[1]

    @staticmethod
    def statsbomb_to_meters(statsbomb_x, statsbomb_y) -> tuple[float, float]:
        return [(120-statsbomb_x)*105/120, (40-statsbomb_y)*68/80]

    @staticmethod
    def calculate_distance(x, y):
        return round(math.hypot(x,y),2)
    
    @pytest.mark.parametrize("image_path",
    create_list_of_paths(create_pathlist())
    )
    def test_detection(self, analyzer, image_path):
        side, distance = self.parse_filename(image_path=image_path)
        data = analyzer.analyze(image=image_path, metadata={**self.METADATA, "goal_side": side})
        meters_x, meters_y = self.statsbomb_to_meters(data["position"]["statsbomb_x"], data["position"]["statsbomb_y"])
        distance_analyzer = self.calculate_distance(x=meters_x, y=meters_y)
        assert abs(distance_analyzer - float(distance)) < self.ERROR_MARGIN , f"Difference between actual and expected distance is greater than {self.ERROR_MARGIN} meters."
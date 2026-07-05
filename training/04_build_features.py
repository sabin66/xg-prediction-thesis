import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd


SHOTS_RAW_PATH = Path("data/processed/shots_raw.csv")
SHOTS_FEATURES_PATH = Path("data/processed/shots_features.csv")
SHOTS_WITHOUT_PENALTIES_PATH = Path("data/processed/shots_features_without_penalties.csv")


GOAL_X = 120
GOAL_Y_CENTER = 40

GOAL_Y_LEFT_POST = 36
GOAL_Y_RIGHT_POST = 44


def parse_value(value):
    if isinstance(value, (dict, list)):
        return value

    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    if isinstance(value, str):
        value = value.strip()

        if value == "" or value.lower() == "nan":
            return None

        try:
            return ast.literal_eval(value)
        except Exception:
            return None

    return None


def get_name(value):
    if isinstance(value, dict):
        return value.get("name")

    return None


def get_location_x(location):
    if isinstance(location, list) and len(location) >= 2:
        return location[0]

    return np.nan


def get_location_y(location):
    if isinstance(location, list) and len(location) >= 2:
        return location[1]

    return np.nan


def get_shot_outcome(shot):
    if isinstance(shot, dict):
        return get_name(shot.get("outcome"))

    return None


def get_shot_body_part(shot):
    if isinstance(shot, dict):
        return get_name(shot.get("body_part"))

    return None


def get_shot_type(shot):
    if isinstance(shot, dict):
        return get_name(shot.get("type"))

    return None


def get_shot_technique(shot):
    if isinstance(shot, dict):
        return get_name(shot.get("technique"))

    return None


def get_statsbomb_xg(shot):
    if isinstance(shot, dict):
        return shot.get("statsbomb_xg")

    return np.nan


def calculate_distance_to_goal(x, y):
    if pd.isna(x) or pd.isna(y):
        return np.nan

    return math.sqrt((GOAL_X - x) ** 2 + (GOAL_Y_CENTER - y) ** 2)


def calculate_angle_to_goal(x, y):
    if pd.isna(x) or pd.isna(y):
        return np.nan

    angle_left = math.atan2(GOAL_Y_LEFT_POST - y, GOAL_X - x)
    angle_right = math.atan2(GOAL_Y_RIGHT_POST - y, GOAL_X - x)

    angle = abs(angle_right - angle_left)

    if angle > math.pi:
        angle = 2 * math.pi - angle

    return angle


def main():
    shots_raw = pd.read_csv(SHOTS_RAW_PATH)

    print("Wczytano shots_raw.csv")
    print("Liczba surowych strzałów:", len(shots_raw))
    print("Kolumny:")
    print(shots_raw.columns.tolist())

    shots_features = pd.DataFrame()

    # shots_features["match_id"] = shots_raw["match_id"]
    # shots_features["shot_id"] = shots_raw["id"]
    shots_features["minute"] = shots_raw["minute"]
    shots_features["second"] = shots_raw["second"]

    locations = shots_raw["location"].apply(parse_value)
    # teams = shots_raw["team"].apply(parse_value)
    # players = shots_raw["player"].apply(parse_value)
    shots = shots_raw["shot"].apply(parse_value)
    play_patterns = shots_raw["play_pattern"].apply(parse_value)

    shots_features["x"] = locations.apply(get_location_x)
    shots_features["y"] = locations.apply(get_location_y)

    # shots_features["team_name"] = teams.apply(get_name)
    # shots_features["player_name"] = players.apply(get_name)
    shots_features["play_pattern"] = play_patterns.apply(get_name)

    shots_features["shot_outcome"] = shots.apply(get_shot_outcome)
    shots_features["shot_body_part"] = shots.apply(get_shot_body_part)
    shots_features["shot_type"] = shots.apply(get_shot_type)
    shots_features["shot_technique"] = shots.apply(get_shot_technique)
    shots_features["statsbomb_xg"] = shots.apply(get_statsbomb_xg)

    shots_features["is_goal"] = shots_features["shot_outcome"].apply(
        lambda outcome: 1 if outcome == "Goal" else 0
    )

    shots_features["under_pressure"] = shots_raw["under_pressure"].apply(
        lambda value: 0 if pd.isna(value) else 1
    )

    shots_features["distance_to_goal"] = shots_features.apply(
        lambda row: calculate_distance_to_goal(row["x"], row["y"]),
        axis=1
    )

    shots_features["angle_to_goal"] = shots_features.apply(
        lambda row: calculate_angle_to_goal(row["x"], row["y"]),
        axis=1
    )

    shots_features = shots_features.dropna(
        subset=[
            "x",
            "y",
            "shot_outcome",
            "shot_body_part",
            "shot_type",
            "distance_to_goal",
            "angle_to_goal"
        ]
    )

    shots_features.to_csv(SHOTS_FEATURES_PATH, index=False)

    shots_without_penalties = shots_features[
        shots_features["shot_type"] != "Penalty"
    ].copy()

    shots_without_penalties.to_csv(SHOTS_WITHOUT_PENALTIES_PATH, index=False)

    model_columns = [
        "minute",
        "second",
        "x",
        "y",
        "shot_body_part",
        "shot_type",
        "shot_technique",
        "play_pattern",
        "under_pressure",
        "distance_to_goal",
        "angle_to_goal",
        "is_goal"
    ]

    shots_model_input = shots_features[model_columns].copy()

    shots_model_input.to_csv("data/processed/shots_model_input.csv", index=False)

    print()
    print("Zapisano plik:", SHOTS_FEATURES_PATH)
    print("Liczba strzałów po przetworzeniu:", len(shots_features))
    print("Liczba goli:", shots_features["is_goal"].sum())
    print("Średnia wartość is_goal:", shots_features["is_goal"].mean())

    print()
    print("Zapisano plik:", SHOTS_WITHOUT_PENALTIES_PATH)
    print("Liczba strzałów bez karnych:", len(shots_without_penalties))

    print()
    print("Podgląd danych:")
    print(shots_features.head(10))


if __name__ == "__main__":
    main()
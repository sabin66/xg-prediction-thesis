from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/statsbomb/open-data/data")

world_cup_2022_matches = pd.read_json(DATA_DIR/"matches/43/106.json")

world_cup_2018_matches = pd.read_json(DATA_DIR/"matches/43/3.json")

world_cup_2022_matches.to_csv("data/processed/matches_world_cup_2022.csv",index=False)

world_cup_2018_matches.to_csv("data/processed/matches_world_cup_2018.csv",index=False)

import pandas as pd 
from pathlib import Path

DATA_DIR = Path("data/raw/statsbomb/open-data/data")

MATCHES_2022_PATH = Path("data/processed/matches_world_cup_2022.csv")

MATCHES_2018_PATH = Path("data/processed/matches_world_cup_2018.csv")

all_shots = []

matches_2022 = pd.read_csv(MATCHES_2022_PATH)
matches_2018 = pd.read_csv(MATCHES_2018_PATH)

matches = pd.concat([matches_2022, matches_2018], ignore_index=True)

match_ids = matches['match_id'].tolist()

for match_id in match_ids:
    match = pd.read_json(DATA_DIR/f"events/{match_id}.json")
    match['type_name'] = match['type'].apply(lambda x: x['name'])
    shots = match[match['type_name'] == "Shot"].copy()
    shots['match_id'] = match_id
    all_shots.append(shots)

shots_raw = pd.concat(all_shots,ignore_index=True)
shots_raw.to_csv("data/processed/shots_raw.csv",index=False)



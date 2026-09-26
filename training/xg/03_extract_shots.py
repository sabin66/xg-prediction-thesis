import pandas as pd
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("data/raw/statsbomb/open-data/data")

PROCESSED_DIR = Path("data/processed")

MATCHES_FILE_PATTERN = "matches_*.csv"

all_shots = []

matches_paths = sorted(PROCESSED_DIR.glob(MATCHES_FILE_PATTERN))

matches = pd.concat([pd.read_csv(path) for path in matches_paths], ignore_index=True)

match_ids = matches['match_id'].drop_duplicates().tolist()

for match_id in tqdm(match_ids):
    match = pd.read_json(DATA_DIR/f"events/{match_id}.json")
    match['type_name'] = match['type'].apply(lambda x: x['name'])
    shots = match[match['type_name'] == "Shot"].copy()
    shots['match_id'] = match_id
    all_shots.append(shots)

shots_raw = pd.concat(all_shots,ignore_index=True)
shots_raw.to_csv("data/processed/shots_raw.csv",index=False)



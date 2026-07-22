import pandas as pd 
from pathlib import Path

DATA_DIR = Path("data/raw/statsbomb/open-data/data")

MATCHES_2022_PATH = Path("data/processed/matches_world_cup_2022.csv")

MATCHES_2018_PATH = Path("data/processed/matches_world_cup_2018.csv")

MATCHES_2018_PATH_CL = Path("data/processed/matches_champions_league_2018.csv")

MATCHES_2017_PATH_CL = Path("data/processed/matches_champions_league_2017.csv")

MATCHES_2016_PATH_CL = Path("data/processed/matches_champions_league_2016.csv")

MATCHES_2015_PATH_CL = Path("data/processed/matches_champions_league_2015.csv")

MATCHES_2014_PATH_CL = Path("data/processed/matches_champions_league_2014.csv")

MATCHES_2013_PATH_CL = Path("data/processed/matches_champions_league_2013.csv")

all_shots = []

matches_2022 = pd.read_csv(MATCHES_2022_PATH)
matches_2018 = pd.read_csv(MATCHES_2018_PATH)
matches_2018_cl = pd.read_csv(MATCHES_2018_PATH_CL)
matches_2017_cl = pd.read_csv(MATCHES_2017_PATH_CL)
matches_2016_cl = pd.read_csv(MATCHES_2016_PATH_CL)
matches_2015_cl = pd.read_csv(MATCHES_2015_PATH_CL)
matches_2014_cl = pd.read_csv(MATCHES_2014_PATH_CL)
matches_2013_cl = pd.read_csv(MATCHES_2013_PATH_CL)

matches = pd.concat([matches_2022, matches_2018, matches_2018_cl, matches_2017_cl, 
                     matches_2016_cl, matches_2015_cl, matches_2015_cl, matches_2014_cl, matches_2013_cl], ignore_index=True)

match_ids = matches['match_id'].tolist()

for match_id in match_ids:
    match = pd.read_json(DATA_DIR/f"events/{match_id}.json")
    match['type_name'] = match['type'].apply(lambda x: x['name'])
    shots = match[match['type_name'] == "Shot"].copy()
    shots['match_id'] = match_id
    all_shots.append(shots)

shots_raw = pd.concat(all_shots,ignore_index=True)
shots_raw.to_csv("data/processed/shots_raw.csv",index=False)



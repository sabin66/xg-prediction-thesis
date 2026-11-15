from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/statsbomb/open-data/data")

competitions = pd.read_json(DATA_DIR/"competitions.json")

world_cup = competitions[competitions["competition_name"].str.contains("World Cup|Champions League|La Liga|Bundesliga|Premier League|Ligue 1|Serie A",case=False,na=False)]

print(world_cup[["competition_id","season_id","competition_name","season_name"]])

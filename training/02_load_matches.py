from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/statsbomb/open-data/data")

world_cup_2022_matches = pd.read_json(DATA_DIR/"matches/43/106.json")

world_cup_2018_matches = pd.read_json(DATA_DIR/"matches/43/3.json")

champions_league_2018_matches = pd.read_json(DATA_DIR/"matches/16/4.json")

champions_league_2017_matches = pd.read_json(DATA_DIR/"matches/16/1.json")

champions_league_2016_matches = pd.read_json(DATA_DIR/"matches/16/2.json")

champions_league_2015_matches = pd.read_json(DATA_DIR/"matches/16/27.json")

champions_league_2014_matches = pd.read_json(DATA_DIR/"matches/16/26.json")

champions_league_2013_matches = pd.read_json(DATA_DIR/"matches/16/25.json")

world_cup_2022_matches.to_csv("data/processed/matches_world_cup_2022.csv",index=False)

world_cup_2018_matches.to_csv("data/processed/matches_world_cup_2018.csv",index=False)

champions_league_2018_matches.to_csv("data/processed/matches_champions_league_2018.csv",index=False)

champions_league_2017_matches.to_csv("data/processed/matches_champions_league_2017.csv",index=False)

champions_league_2016_matches.to_csv("data/processed/matches_champions_league_2016.csv",index=False)

champions_league_2015_matches.to_csv("data/processed/matches_champions_league_2015.csv",index=False)

champions_league_2014_matches.to_csv("data/processed/matches_champions_league_2014.csv",index=False)

champions_league_2013_matches.to_csv("data/processed/matches_champions_league_2013.csv",index=False)

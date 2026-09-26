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

laliga_2020_matches = pd.read_json(DATA_DIR/"matches/11/90.json")

laliga_2019_matches = pd.read_json(DATA_DIR/"matches/11/42.json")

laliga_2018_matches = pd.read_json(DATA_DIR/"matches/11/4.json")

laliga_2017_matches = pd.read_json(DATA_DIR/"matches/11/1.json")

laliga_2016_matches = pd.read_json(DATA_DIR/"matches/11/2.json")

laliga_2015_matches = pd.read_json(DATA_DIR/"matches/11/27.json")

laliga_2014_matches = pd.read_json(DATA_DIR/"matches/11/26.json")

laliga_2013_matches = pd.read_json(DATA_DIR/"matches/11/25.json")

laliga_2012_matches = pd.read_json(DATA_DIR/"matches/11/24.json")

laliga_2011_matches = pd.read_json(DATA_DIR/"matches/11/23.json")

laliga_2010_matches = pd.read_json(DATA_DIR/"matches/11/22.json")

laliga_2009_matches = pd.read_json(DATA_DIR/"matches/11/21.json")

laliga_2008_matches = pd.read_json(DATA_DIR/"matches/11/41.json")

laliga_2007_matches = pd.read_json(DATA_DIR/"matches/11/40.json")

laliga_2006_matches = pd.read_json(DATA_DIR/"matches/11/39.json")

laliga_2005_matches = pd.read_json(DATA_DIR/"matches/11/38.json")

laliga_2004_matches = pd.read_json(DATA_DIR/"matches/11/37.json")

seriea_2015_matches = pd.read_json(DATA_DIR/"matches/12/27.json")

premierleague_2015_matches = pd.read_json(DATA_DIR/"matches/2/27.json")

premierleague_2003_matches = pd.read_json(DATA_DIR/"matches/2/44.json")

ligue1_2022_matches = pd.read_json(DATA_DIR/"matches/7/235.json")

ligue1_2021_matches = pd.read_json(DATA_DIR/"matches/7/108.json")

ligue1_2015_matches = pd.read_json(DATA_DIR/"matches/7/27.json")

bundsliga_2023_matches = pd.read_json(DATA_DIR/"matches/9/281.json")

bundsliga_2015_matches = pd.read_json(DATA_DIR/"matches/9/27.json")


# Saving to files

world_cup_2022_matches.to_csv("data/processed/matches_world_cup_2022.csv",index=False)

world_cup_2018_matches.to_csv("data/processed/matches_world_cup_2018.csv",index=False)

champions_league_2018_matches.to_csv("data/processed/matches_champions_league_2018.csv",index=False)

champions_league_2017_matches.to_csv("data/processed/matches_champions_league_2017.csv",index=False)

champions_league_2016_matches.to_csv("data/processed/matches_champions_league_2016.csv",index=False)

champions_league_2015_matches.to_csv("data/processed/matches_champions_league_2015.csv",index=False)

champions_league_2014_matches.to_csv("data/processed/matches_champions_league_2014.csv",index=False)

champions_league_2013_matches.to_csv("data/processed/matches_champions_league_2013.csv",index=False)

laliga_2020_matches.to_csv("data/processed/matches_laliga_2020.csv", index=False)

laliga_2019_matches.to_csv("data/processed/matches_laliga_2019.csv", index=False)

laliga_2018_matches.to_csv("data/processed/matches_laliga_2018.csv", index=False)

laliga_2017_matches.to_csv("data/processed/matches_laliga_2017.csv", index=False)

laliga_2016_matches.to_csv("data/processed/matches_laliga_2016.csv", index=False)

laliga_2015_matches.to_csv("data/processed/matches_laliga_2015.csv", index=False)

laliga_2014_matches.to_csv("data/processed/matches_laliga_2014.csv", index=False)

laliga_2013_matches.to_csv("data/processed/matches_laliga_2013.csv", index=False)

laliga_2012_matches.to_csv("data/processed/matches_laliga_2012.csv", index=False)

laliga_2011_matches.to_csv("data/processed/matches_laliga_2011.csv", index=False)

laliga_2010_matches.to_csv("data/processed/matches_laliga_2010.csv", index=False)

laliga_2009_matches.to_csv("data/processed/matches_laliga_2009.csv", index=False)

laliga_2008_matches.to_csv("data/processed/matches_laliga_2008.csv", index=False)

laliga_2007_matches.to_csv("data/processed/matches_laliga_2007.csv", index=False)

laliga_2006_matches.to_csv("data/processed/matches_laliga_2006.csv", index=False)

laliga_2005_matches.to_csv("data/processed/matches_laliga_2005.csv", index=False)

laliga_2004_matches.to_csv("data/processed/matches_laliga_2004.csv", index=False)

seriea_2015_matches.to_csv("data/processed/matches_seriea_2015.csv", index=False)

premierleague_2015_matches.to_csv("data/processed/matches_premierleague_2015.csv", index=False)

premierleague_2003_matches.to_csv("data/processed/matches_premierleague_2003.csv", index=False)

ligue1_2022_matches.to_csv("data/processed/matches_ligue1_2022.csv", index=False)

ligue1_2021_matches.to_csv("data/processed/matches_ligue1_2021.csv", index=False)

ligue1_2015_matches.to_csv("data/processed/matches_ligue1_2015.csv", index=False)

bundsliga_2023_matches.to_csv("data/processed/matches_bundsliga_2023.csv", index=False)

bundsliga_2015_matches.to_csv("data/processed/matches_bundsliga_2015.csv", index=False)

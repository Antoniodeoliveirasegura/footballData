# Football Data Analyzer

Premier League team performance analysis and season outcome prediction using Gradient Boosting, with data sourced from FotMob via the `soccerdata` library.

## What It Does

- Pulls team match stats (xG, defence, passes, attack, duels, discipline) across multiple seasons via FotMob
- Trains a Gradient Boosting classifier to predict end-of-season team outcomes:
  - `2` — League champion
  - `1` — Top 4 finish (Champions League)
  - `0` — Mid-table
  - `-1` — Relegation zone (bottom 3)
- Uses SMOTE to handle class imbalance between champions/relegated vs mid-table teams
- `football10Match.py` — variant that uses only the first 10 matches of a season to predict final standings

## Usage

```bash
python3 football.py        # full season prediction
python3 football10Match.py # early-season prediction (first 10 matches)
```

## Setup

```bash
pip install -r requirements.txt
```

**Requirements:** soccerdata, pandas, numpy, scikit-learn, imbalanced-learn, matplotlib, seaborn

## Data

- `cleaned_season_totals_with_pts.csv` — aggregated season stats with final points
- `season_totals_with_pts.csv` — raw season totals before cleaning

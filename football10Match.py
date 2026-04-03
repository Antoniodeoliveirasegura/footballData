from soccerdata import FotMob
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# --- Config ---
seasons = [f"{year}-{str(year+1)[-2:]}" for year in range(2015, 2023)]
league = 'ENG-Premier League'
max_games = 10  # Only use first N games per team
all_data = []

# --- Helper: load stat for early games ---
def safe_stat_early(fotmob, stat_type, season, max_games=10):
    try:
        df = fotmob.read_team_match_stats(stat_type=stat_type).reset_index()
        df.columns = [col.lower() for col in df.columns]
        df['match_date'] = pd.to_datetime(df['match_date'])
        df = df.sort_values(by=['team', 'match_date'])
        df = df.groupby('team').head(max_games)
        return df.groupby('team', as_index=False).mean(numeric_only=True)
    except Exception as e:
        print(f"[!] {stat_type} failed for season {season}: {e}")
        return None

# --- Process each season ---
for season in seasons:
    print(f"\n--- Processing season {season} ---")
    fotmob = FotMob(leagues=league, seasons=season)

    try:
        table = fotmob.read_league_table()
        table.columns = [col.lower() for col in table.columns]
        table = table[['team', 'pts']]
        table = table.sort_values(by='pts', ascending=False).reset_index(drop=True)
        table['rank'] = table.index + 1
    except:
        print(f"[!] Failed to load league table for {season}, skipping.")
        continue

    def label_team(rank):
        if rank == 1:
            return 2       # Champion
        elif rank <= 4:
            return 1       # Top 4
        elif rank >= 18:
            return -1      # Bottom 3
        else:
            return 0       # Mid-table

    table['label'] = table['rank'].apply(label_team)
    table['season'] = season

    # --- Load multiple stat types (early matches only) ---
    stat_types = ['Expected goals (xG)', 'Defence', 'Passes', 'Attack', 'Duels', 'Discipline']
    merged = table
    added_stats = 0

    for stype in stat_types:
        df = safe_stat_early(fotmob, stype, season, max_games=max_games)
        if df is not None:
            merged = merged.merge(df, on='team', how='left')
            added_stats += 1

    if added_stats < 3:
        print(f"[!] Skipping season {season}: too few early-game stats.\n")
        continue

    all_data.append(merged)

# --- Exit if nothing usable ---
if not all_data:
    print("[!] No valid data collected. Exiting.")
    exit()

# --- Combine all valid seasons ---
features = pd.concat(all_data, ignore_index=True)
features = features.fillna(features.mean(numeric_only=True))

# --- Train/test split ---
X = features.select_dtypes(include='number').drop(columns=['pts', 'rank', 'label'])
y = features['label']

# --- Apply SMOTE to fix class imbalance ---
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, stratify=y_resampled, test_size=0.25, random_state=42)

# --- Gradient Boosting Classifier ---
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --- Report ---
print("\n--- Multi-Class Classification Report (First 10 Games Only) ---")
print(classification_report(y_test, y_pred, zero_division=0))

# --- Feature importances ---
importances = model.feature_importances_
feat_names = X.columns
top_n = 10
top_idx = np.argsort(importances)[::-1][:top_n]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[top_idx], y=np.array(feat_names)[top_idx], palette='viridis')
plt.title("Top Feature Importances (First 10 Games)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred, labels=[2, 1, 0, -1])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Champion", "Top 4", "Mid", "Bottom 3"],
            yticklabels=["Champion", "Top 4", "Mid", "Bottom 3"])
plt.title("Confusion Matrix (First 10 Games)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

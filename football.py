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
all_data = []

# --- Helper: safe stat loader ---
def safe_stat(fotmob, stat_type, season):
    try:
        df = fotmob.read_team_match_stats(stat_type=stat_type).reset_index()
        df.columns = [col.lower() for col in df.columns]
        return df.groupby('team', as_index=False).mean(numeric_only=True)
    except ValueError:
        print(f"[!] Skipping stat '{stat_type}' for season {season}")
        return None

# --- Process each season ---
for season in seasons:
    print(f"\n--- Processing season {season} ---")
    fotmob = FotMob(leagues=league, seasons=season)

    # League Table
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

    # --- Load as many stat types as possible ---
    stat_types = ['Expected goals (xG)', 'Defence', 'Passes', 'Attack', 'Duels', 'Discipline']
    merged = table
    added_stats = 0

    for stype in stat_types:
        df = safe_stat(fotmob, stype, season)
        if df is not None:
            merged = merged.merge(df, on='team', how='left')
            added_stats += 1

    if added_stats < 3:
        print(f"[!] Skipping season {season}: too few stats available.\n")
        continue

    all_data.append(merged)

# --- Check if any data was collected ---
if not all_data:
    print("[!] No valid season data to process. Exiting.")
    exit()

# --- Combine all valid seasons ---
features = pd.concat(all_data, ignore_index=True)
features = features.fillna(features.mean(numeric_only=True))

# --- Features & labels ---
X = features.select_dtypes(include='number').drop(columns=['pts', 'rank', 'label'])
y = features['label']

# --- Apply SMOTE for class balancing ---
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, stratify=y_resampled, test_size=0.25, random_state=42)

# --- Gradient Boosting Classifier ---
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --- Evaluation ---
print("\n--- Multi-Class Classification Report ---")
print(classification_report(y_test, y_pred, zero_division=0))

# --- Feature importances ---
importances = model.feature_importances_
feat_names = X.columns
top_n = 10
top_idx = np.argsort(importances)[::-1][:top_n]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[top_idx], y=np.array(feat_names)[top_idx], palette='viridis')
plt.title("Top Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred, labels=[2, 1, 0, -1])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Champion", "Top 4", "Mid", "Bottom 3"],
            yticklabels=["Champion", "Top 4", "Mid", "Bottom 3"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Add predictions and labels back to original data
features_labeled = features.copy()
features_labeled['label'] = y

# Compute average stat per class
means_by_class = features_labeled.groupby('label').mean(numeric_only=True).T
means_by_class.columns = ['Bottom 3', 'Mid', 'Top 4', 'Champion']
means_by_class = means_by_class[[ 'Champion', 'Top 4', 'Mid', 'Bottom 3' ]]  # reorder

# Sort features by Champion stat value
champion_top_stats = means_by_class.sort_values(by='Champion', ascending=False)

print("\n📊 Top Stats for Champions vs Other Tiers:")
print(champion_top_stats.head(15))

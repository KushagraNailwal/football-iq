import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Get project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load processed dataset
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "matches.csv"
)

df = pd.read_csv(DATA_PATH)

# Create output folder
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed", "charts")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 1. Match Result Distribution
# ==========================================

plt.figure(figsize=(10, 6))

sns.countplot(data=df, x="Target", order=["H", "D", "A"])

plt.title("Premier League Match Result Distribution")
plt.xlabel("Match Result")
plt.ylabel("Number of Matches")

plt.savefig(
    os.path.join(OUTPUT_DIR, "match_results.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 2. Goals Distribution
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(df["FTHG"], bins=10, kde=True, label="Home Goals")
sns.histplot(df["FTAG"], bins=10, kde=True, label="Away Goals")

plt.title("Distribution of Goals")
plt.xlabel("Goals")
plt.ylabel("Frequency")
plt.legend()

plt.savefig(
    os.path.join(OUTPUT_DIR, "goals_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 3. Average Goals Per Season
# ==========================================

season_goals = df.groupby("Season")[["FTHG", "FTAG"]].mean()

plt.figure(figsize=(12, 6))

season_goals.plot(kind="bar", ax=plt.gca())

plt.title("Average Goals Per Match by Season")
plt.xlabel("Season")
plt.ylabel("Average Goals")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "season_goals.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 4. Top 10 Highest Scoring Teams
# ==========================================

team_goals = df.groupby("HomeTeam")["FTHG"].sum()

team_goals = team_goals.sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(x=team_goals.values, y=team_goals.index)

plt.title("Top 10 Teams by Home Goals Scored")
plt.xlabel("Total Home Goals")
plt.ylabel("Team")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "top_teams.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 5. Home vs Away Win Percentage
# ==========================================

result_percentage = df["Target"].value_counts(normalize=True) * 100

result_percentage = result_percentage.reindex(
    ["H", "D", "A"], fill_value=0
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=["Home Win", "Draw", "Away Win"],
    y=result_percentage.values
)

plt.title("Home vs Away Win Percentage")
plt.xlabel("Match Result")
plt.ylabel("Percentage of Matches (%)")

for i, value in enumerate(result_percentage.values):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center")

plt.savefig(
    os.path.join(OUTPUT_DIR, "win_percentage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 6. Top 10 Teams by Total Goals
# ==========================================

home_goals = df.groupby("HomeTeam")["FTHG"].sum()

away_goals = df.groupby("AwayTeam")["FTAG"].sum()

total_goals = home_goals.add(away_goals, fill_value=0)

total_goals = total_goals.sort_values(
    ascending=False
).head(10)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=total_goals.values,
    y=total_goals.index
)

plt.title("Top 10 Teams by Total Goals Scored")
plt.xlabel("Total Goals")
plt.ylabel("Team")

plt.savefig(
    os.path.join(OUTPUT_DIR, "top_total_goals.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 7. Top 10 Teams by Clean Sheets
# ==========================================

# Home teams that conceded zero goals
home_clean_sheets = df[df["FTAG"] == 0].groupby(
    "HomeTeam"
).size()

# Away teams that conceded zero goals
away_clean_sheets = df[df["FTHG"] == 0].groupby(
    "AwayTeam"
).size()

# Combine home and away clean sheets
total_clean_sheets = home_clean_sheets.add(
    away_clean_sheets,
    fill_value=0
)

total_clean_sheets = total_clean_sheets.sort_values(
    ascending=False
).head(10)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=total_clean_sheets.values,
    y=total_clean_sheets.index
)

plt.title("Top 10 Teams by Clean Sheets")
plt.xlabel("Number of Clean Sheets")
plt.ylabel("Team")

plt.savefig(
    os.path.join(OUTPUT_DIR, "top_clean_sheets.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 8. Correlation Heatmap

important_features = [
    "FTHG", "FTAG",
    "HTHG", "HTAG",
    "HS", "AS",
    "HST", "AST",
    "HC", "AC",
    "HF", "AF",
    "HY", "AY",
    "HR", "AR"
]

# Select only available columns
features = [col for col in important_features if col in df.columns]

plt.figure(figsize=(12, 8))

correlation = df[features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title("Correlation Heatmap of Football Statistics")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# Completion Message
# ==========================================

print("\nEDA completed successfully!")

print("\nGenerated Charts:")

charts = [
    "match_results.png",
    "goals_distribution.png",
    "season_goals.png",
    "top_teams.png",
    "win_percentage.png",
    "top_total_goals.png",
    "top_clean_sheets.png",
    "correlation_heatmap.png"
]

for chart in charts:
    print("✔", chart)

print("\nAll charts saved in:", OUTPUT_DIR)